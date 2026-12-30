//! Decompose typed device MIR into ordered recipe or elementwise kernel subchains.
//!
//! This is a planning boundary, not HIR lowering or general MIR optimization. The shared planner
//! in `device_program_plans` resolves one collection recipe per kernel; this module chooses
//! statement groups, records local-based producer/consumer edges and output sets, and rebuilds
//! synthetic functions for that planner and downstream emission. It does not differentiate
//! programs, select launchable entries, choose a target runtime, or emit device code.
//!
//! Callers provide a device candidate and the matching `MirValidationContext`: local, temp,
//! layout, and semantic type IDs must resolve against that snapshot. `range` specializes
//! multi-block integer/bool control into one bounded straight-line body only when the executed
//! control path is statically decidable. Runtime-dependent control is refused on this path;
//! structured lane-form lowering is a separate route. Other statements are grouped by their
//! reads, not independently proven device-safe here. Device classification and ABI synthesis
//! remain separate gates, and the buffer limit is a splitting heuristic, not a universal ABI
//! capacity certificate.
//!
//! Outputs retain local/temp IDs for straight-line sources; expanded sources version definitions
//! and own their new statement snapshot, selected through `source_function`. Groups are ordered,
//! but need not be contiguous: dead recipes may be omitted and constants copied into their
//! readers. Every derived `consumes` index points backward; edges record matching written/read
//! locals, not aliases or CFG reaching definitions. Before multi-output reconstruction, callers
//! intern tuple types in a mutable copy of the matching type table. Synthetic functions reuse
//! the source function ID and declarations; they are emission views, not independently validated
//! program members.
//!
//! Unsupported expansion, grouping, recipe/shape resolution, packed admission, explicit-output
//! stores, or bounded storage-budget splitting return `PlanMappingError` without partial output.
//! Elementwise expression-planning barriers instead leave an absent optional payload; success is
//! not proof of an executable elementwise kernel. Inputs are not mutated; only the explicit tuple
//! interning helper mutates its supplied table. There are no diagnostics, files, processes, or
//! launches here. The `device_program` constructor consumes these plans and rechecks signatures;
//! `device::safe` separately uses the structural result-aggregation slot analysis.
//!
//! # Staged bodies
//!
//! With `split_recipes`, a body is planned as ordered stages instead of one fused group. A
//! splittable recipe (a matrix product, a transpose, or a row operation) owns its own stage,
//! and the elementwise computation around it is a stage of its own, in either direction: a
//! computed prefix before a transpose and a pointwise tail after it each form a stage. A stage's
//! statements keep source order within the stage, and plain moves stay in the stage that reads
//! them. Each intermediate is the producer stage's `outputs` buffer, consumed by name in the next
//! stage's `consumes`, and it lives from the producer's launch until the last consumer's launch;
//! per-stage indexing reads the stage's own source or result index, so neither a prefix's slots nor
//! its lane position leak into the transpose or the tail. Each stage is one launch, so staging
//! never fuses two of them into a single launch. Provenance is the final stage's output parameter:
//! an explicit-output store is what the last stage publishes (and it fails closed when it cannot).
//! Forms the planner cannot sign keep their named refusals rather than being staged. The shared
//! staged-body vocabulary is planned with prior work; this module assumes no interface from that work.

mod range;

/// Structural result-aggregation slots and their recognizer, owned by
/// [`radix_mir::device::result_aggregation`].
pub use radix_mir::device::{ResultAggregationSlots, multi_output_result_aggregation_slots};

use crate::device_program_plans::{
    PlanMappingError, data_flow_element_ty_and_count, resolve_subchain_plan,
};
use crate::elementwise_plan::{ElementwisePlan, plan_elementwise};
use crate::kernel_plan::CollectionKernelPlan;
use radix_mir::abi::{DEFAULT_STORAGE_BUFFER_LIMIT, StorageBufferLimitRecord};
use radix_mir::collection_recipe_ops::{is_elementwise_collection_op, is_recipe_op};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirFunction,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValueKind,
};
// Tests build collection-call fixtures through the same types used by the shared classifiers.
#[cfg(test)]
use radix_mir::{MirCollectionOp, MirIntrinsic, MirRuntimeCall};
use radix_types::{Type, TypeId, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

// Bound cut search work even when many adjacent statement boundaries cannot satisfy the ABI.
const PD18_MAX_CANDIDATES: usize = 25;

/// One ordered group of source statements and the data-flow facts needed to emit it.
///
/// A group resolves to one recipe plan or `Elementwise`. Indices refer to the straight-line
/// source snapshot's sole block; constant sinking and dead-recipe removal can make them
/// non-contiguous. The `statements` indices and local IDs lose their meaning if that snapshot is
/// reordered or remapped. Public fields can be constructed or changed by callers, so these
/// invariants describe derived values, not validation enforced by the type.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelSubchain {
    /// Source snapshot statement indices, in order; constants can appear in multiple groups.
    pub statements: Vec<usize>,
    /// Shared collection classification; `Elementwise` does not itself prove device-safe
    /// emission.
    pub plan: CollectionKernelPlan,
    /// Expression payload for an elementwise group that passed `plan_elementwise`. `None` means
    /// either a recipe plan or a rejected elementwise candidate; the barrier error is not
    /// retained and the collection classification remains `Elementwise`.
    pub elementwise_plan: Option<ElementwisePlan>,
    /// Earlier subchain indices whose written locals intersect this group's external inputs.
    /// Derived in ascending index order without duplicates; empty for an independent root. This
    /// tracks all matching earlier writers, not a general reaching-definitions analysis.
    pub consumes: Vec<usize>,
    /// Last local destination in statement order, or `None` if no statement writes a local. This
    /// is recorded even if no later group consumes it; use `outputs` for exposed buffer locals.
    pub produced: Option<MirLocalId>,
    /// Locals exposed as kernel outputs, with primary output first where applicable. An
    /// intermediate recipe keeps its result first, then later-consumed writes in ascending local
    /// ID order; an intermediate elementwise group exposes later-consumed writes in that order.
    /// The final group exposes written return-tuple fields in tuple order, or its written return
    /// local. The vector can be empty, including for a purely explicit-output-parameter shape.
    /// Multi-output synthetic returns flatten into distinct ABI output resources.
    pub outputs: Vec<MirLocalId>,
    /// Explicit mutable output parameter carried by the group's indexed-view ABI, if needed.
    /// `None` means no override: no parameter store, or the return/recipe ABI already binds it.
    /// A group storing two parameters, two groups storing one parameter, or a statement read
    /// of the stored parameter rejects decomposition rather than silently losing the write.
    /// Slicing itself closes each group right after its non-returned output-parameter store,
    /// so one group per stored parameter is the ordinary shape, not the exception.
    /// Independent whole-tensor parameter stores of one domain fuse one level up: the
    /// constructor prefers the whole-function ABI, which binds further `mut` outputs of the
    /// first one's type as extra outputs, so both stores emit as one kernel. Inside a
    /// decomposition, consecutive single-store slices of one domain that read nothing the
    /// earlier slice wrote also merge (`fuse_adjacent_output_stores`), so a scalar entry return
    /// beside two stores is one two-output subchain plus the scalar. Stores of differing or
    /// runtime-shaped domains keep one kernel each.
    /// `build_subchain_function` retains this parameter; the device-program constructor selects
    /// `explicit_output_subchain_signature`, which verifies its ABI `source_local`, before
    /// emitting resources. The elementwise planner also selects one output root. The tests
    /// `independent_elementwise_output_stores_record_decomposition` and
    /// `reading_the_output_parameter_fails_closed` pin the group and read barriers.
    pub output_param: Option<MirLocalId>,
    /// Further `mut` output parameters a fused slice stores into after `output_param`, in
    /// store order. Each shares the primary output's domain and is never read; the synthetic
    /// function carries it with its `MutRef` mode so the ABI binds it as an extra output.
    pub extra_output_params: Vec<MirLocalId>,
}

impl Eq for KernelSubchain {}

impl KernelSubchain {
    /// Borrow the optional expression payload without retrying planning.
    ///
    /// `None` has the same recipe-or-barrier meaning as [`Self::elementwise_plan`].
    #[must_use]
    pub fn expression_plan(&self) -> Option<&ElementwisePlan> {
        self.elementwise_plan.as_ref()
    }
}

/// Ordered subchain plan for one source function; empty when no statements survive grouping.
///
/// It stores statement indices into the source or an owned emission snapshot.
/// Reconstruct using the same original source and compatible type table. A resident-view
/// snapshot interprets one source parameter with logical view axes; use
/// [`Self::resident_view_source`] to bind that input to the original physical buffer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KernelDecomposition {
    /// Groups in derived order; each dependency in `consumes` refers to an earlier position. An
    /// empty vector is not a refusal: empty bodies and bodies containing only skipped dead
    /// recipes can produce it. The constructor decides how to materialize such a body.
    pub subchains: Vec<KernelSubchain>,
    // Range expansion or resident-view substitution owns the indexed emission snapshot.
    expanded_source: Option<Box<MirFunction>>,
    resident_view_source: Option<MirLocalId>,
}

impl Eq for KernelDecomposition {}

impl KernelDecomposition {
    /// Original parameter supplying the physical storage for a logical resident-view input.
    /// Its original type and shape remain the caller-facing buffer contract.
    #[must_use]
    pub fn resident_view_source(&self) -> Option<MirLocalId> {
        self.resident_view_source
    }
}

/// Whether a multi-block body contains any recipe operation requiring static expansion.
///
/// The constructor uses this predicate to avoid selecting a whole-body recipe plan before
/// specializing control flow. It scans every block, including unreachable ones, without checking
/// whether expansion will succeed. `false` also covers empty and single-block functions; it is
/// not a device-safety or well-formedness verdict. Multi-block lane-form loops without collection
/// recipes can retain their separate structured lowering.
#[must_use]
pub fn requires_static_expansion(function: &MirFunction) -> bool {
    function.blocks.len() != 1
        && function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| crate::device_program_plans::recipe_statement(statement).is_some())
}

/// Re-derive the decomposition a device program was built from, for an emitter that sees only the
/// program: the plain grouping when it yields `kernels` subchains, otherwise the recipe-splitting
/// grouping ([`decompose_kernel_function_split`]) when that does, otherwise the plain one.
///
/// A split grouping only ever adds groups, so the two agree on the count exactly when they are the
/// same grouping; `kernels` is the number of the program's kernel units of `function`.
///
/// # Errors
///
/// As [`decompose_kernel_function_with_limit`], from the plain grouping.
pub fn decompose_kernel_function_matching(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
    resident_transposes: bool,
    kernels: usize,
) -> Result<KernelDecomposition, PlanMappingError> {
    let plain =
        decompose_kernel_function_with_options(function, validation, limit, resident_transposes)?;
    if plain.subchains.len() == kernels {
        return Ok(plain);
    }
    match decompose_kernel_function_split(function, validation, limit, resident_transposes, true) {
        Ok(split) if split.subchains.len() == kernels => Ok(split),
        _ => Ok(plain),
    }
}

/// Group one device candidate using the shared conservative storage-buffer limit.
///
/// Delegates to [`decompose_kernel_function_with_limit`]. The context must resolve this source's
/// types and layouts; static control flow is specialized here, but device safety is not
/// revalidated. No source statements or context tables are changed.
///
/// # Errors
///
/// Returns [`PlanMappingError`] for unsupported grouping, plan resolution, packed admission,
/// explicit-output use, or an oversized elementwise body that the bounded splitter cannot admit.
/// An elementwise expression barrier is retained as an absent payload, not a returned error.
pub fn decompose_kernel_function(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<KernelDecomposition, PlanMappingError> {
    decompose_kernel_function_with_limit(function, validation, DEFAULT_STORAGE_BUFFER_LIMIT)
}

/// Group a device candidate using an explicit target storage-buffer capacity.
///
/// Splits at recipe boundaries and independent producer lineages, skips recipe statements whose
/// local destination is never read, sinks eligible constants, and derives plans and local-based
/// edges from the resulting groups. Returned tuple assembly is an ABI boundary, not a new join.
///
/// `function` and `validation` must describe the same typed device candidate. This pass does not
/// validate arbitrary calls or terminators as device-safe. The limit applies to splitting an
/// oversized single-group elementwise body returning a reconstructible tuple; it is not a final
/// ABI capacity proof for every recipe or already-multigroup body. Consumers still synthesize and
/// validate each group's emission signature. An elementwise planning barrier is represented by
/// `None` in `elementwise_plan`, not an error from this function. With no surviving statements,
/// success contains an empty subchain vector; callers decide whether the original empty body has
/// an admissible whole-function signature.
///
/// Multi-block expansion is bounded by 4096 block visits and 4096 retained statements. It can
/// reject projected storage, parameter mutation, unsupported computation/exits, unresolved
/// reads, integer overflow, or exhausted IDs even when a branch condition is statically known.
/// A single-block input bypasses expansion; it is not thereby checked for every such restriction.
///
/// # Errors
///
/// Returns [`PlanMappingError`] for missing blocks, runtime-dependent or oversized control-flow
/// expansion, unsupported collection operations,
/// unresolved recipe contracts/plans, packed-operation refusal, unsupported mutable-output use,
/// or an oversized elementwise body with no admitted split. The splitter examines at most 25
/// candidate ends per cut; refusal need not mean that no possible partition exists.
pub fn decompose_kernel_function_with_limit(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
) -> Result<KernelDecomposition, PlanMappingError> {
    decompose_kernel_function_with_options(function, validation, limit, false)
}

/// [`decompose_kernel_function_with_limit`], optionally folding resident transposes.
///
/// With `resident_transposes`, a resident transpose (`radix_mir::resident_transpose`, which
/// also recognizes the rank-2 `[1, 0]` permute swap) joins its product's group, which then
/// carries `MatMulPlan::right_transposed`: one launch that reads the source parameter
/// out-major when no intervening statements separate them. Otherwise the
/// view materializes. Without the option a transpose stays its own recipe and temporary; an
/// eligible resident permute swap may still fold, while other permutations materialize.
///
/// # Errors
///
/// As [`decompose_kernel_function_with_limit`].
pub fn decompose_kernel_function_with_options(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
    resident_transposes: bool,
) -> Result<KernelDecomposition, PlanMappingError> {
    decompose_kernel_function_split(function, validation, limit, resident_transposes, false)
}

fn active_resident_transposes(
    function: &MirFunction,
    block: &MirBlock,
    validation: &MirValidationContext<'_>,
    resident_transposes: bool,
    recognizes_permute_swap: bool,
) -> Vec<radix_mir::resident_transpose::ResidentTranspose> {
    radix_mir::resident_transpose::resident_transposes(function, validation)
        .into_iter()
        .filter(|resident| {
            resident_transposes
                || (recognizes_permute_swap
                    && function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                        resident.is_view_statement(statement)
                            && matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                            if matches!(&call.intrinsic, radix_mir::MirIntrinsic::TensorPermute(map) if map.as_slice() == [1, 0]))
                    }))
        })
        .filter(|resident| {
            // Only a view and its forward may precede the product in its slice. Other
            // statements can open another group and strand the view.
            let Some(start) = block.statements.iter().position(|s| {
                matches!(s.kind, MirStatementKind::RuntimeCall { .. })
                    && resident.is_view_statement(s)
            }) else {
                return false;
            };
            let Some(end) = block.statements.iter().position(|s| {
                matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMatMul)
                        && call.args.get(1).is_some_and(|arg| resident.is_view_operand(arg)))
            }) else {
                return false;
            };
            start < end
                && block.statements[start + 1..end]
                    .iter()
                    .all(|s| resident.is_view_statement(s))
        })
        .collect()
}

fn is_unprojected_temp(operand: &MirOperand, temp: MirTempId) -> bool {
    match operand {
        MirOperand::Temp(id) => *id == temp,
        MirOperand::Place(place) => {
            place.projections.is_empty() && place.base == MirPlaceBase::Temp(temp)
        }
        _ => false,
    }
}

fn terminator_writes_slot(terminator: &MirTerminatorKind, slot: &MirPlaceBase) -> bool {
    match terminator {
        MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } => {
            destination
                .as_ref()
                .is_some_and(|place| &place.base == slot)
                || &error_place.base == slot
        }
        _ => false,
    }
}

/// Promote inline non-resident `TensorTranspose` temporaries that feed the left
/// operand of a `TensorMatMul` into fresh locals before slicing.
///
/// Subchain buffer identities and `consumes` edges are local-based, and
/// `MatMulPlan` only folds resident right-operand transposes. Leaving an inline
/// left transpose in a temporary drops the producer/consumer edge and fails ABI
/// synthesis with `recipe operand must reference a tensor local`. Works for both
/// value-returning bodies and explicit `MutRef` output-parameter bodies (`dw ⇇
/// x⊺ ⋅ dr`) without relaxing `range::expand`'s parameter-mutation guard.
fn promote_inline_left_transpose_temps(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    resident_transposes: bool,
    recognizes_permute_swap: bool,
) -> Option<MirFunction> {
    if function.blocks.len() != 1 {
        return None;
    }
    let block = &function.blocks[0];
    let residents = active_resident_transposes(
        function,
        block,
        validation,
        resident_transposes,
        recognizes_permute_swap,
    );
    let mut candidates: Vec<(MirTempId, usize, MirTemp)> = Vec::new();
    for (def_idx, statement) in block.statements.iter().enumerate() {
        let MirStatementKind::RuntimeCall {
            destination:
                Some(MirPlace {
                    base: MirPlaceBase::Temp(temp),
                    projections,
                    ..
                }),
            call,
        } = &statement.kind
        else {
            continue;
        };
        if !projections.is_empty()
            || call.intrinsic
                != radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorTranspose)
        {
            continue;
        }
        let slot = MirPlaceBase::Temp(*temp);
        if residents
            .iter()
            .any(|resident| resident.destination_slot() == slot)
        {
            continue;
        }
        let Some(decl) = function.temps.iter().find(|decl| decl.id == *temp) else {
            continue;
        };
        let def_count = block
            .statements
            .iter()
            .filter(|other| {
                radix_mir::read_analysis::statement_destination_place(other)
                    .is_some_and(|place| place.base == slot)
            })
            .count();
        if def_count != 1 || terminator_writes_slot(&block.terminator.kind, &slot) {
            continue;
        }
        if radix_mir::read_analysis::terminator_read_slots(&block.terminator.kind).contains(&slot) {
            continue;
        }
        let total_reads: usize = block
            .statements
            .iter()
            .flat_map(radix_mir::read_analysis::statement_read_slots)
            .filter(|read| *read == slot)
            .count();
        let mut matmul_reads = 0usize;
        let mut feeds_left = false;
        for (reader_idx, reader) in block.statements.iter().enumerate() {
            if reader_idx <= def_idx {
                continue;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &reader.kind else {
                continue;
            };
            if call.intrinsic
                != radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMatMul)
            {
                continue;
            }
            for (arg_idx, arg) in call.args.iter().enumerate() {
                if is_unprojected_temp(arg, *temp) {
                    matmul_reads += 1;
                    if arg_idx == 0 {
                        feeds_left = true;
                    }
                }
            }
        }
        if feeds_left && total_reads == matmul_reads {
            candidates.push((*temp, def_idx, decl.clone()));
        }
    }
    if candidates.is_empty() {
        return None;
    }
    let mut snapshot = function.clone();
    let mut next_local = snapshot
        .locals
        .iter()
        .map(|local| local.id.0)
        .chain(snapshot.params.iter().map(|param| param.local.0))
        .max()
        .unwrap_or(0);
    for (temp, def_idx, decl) in candidates {
        next_local = next_local.checked_add(1)?;
        let fresh = MirLocalId(next_local);
        snapshot.locals.push(radix_mir::MirLocal {
            id: fresh,
            name: None,
            ty: decl.ty,
            mutable: false,
            span: decl.span,
        });
        if let MirStatementKind::RuntimeCall { destination, .. } =
            &mut snapshot.blocks[0].statements[def_idx].kind
        {
            *destination = Some(MirPlace::local(fresh));
        }
        for reader in &mut snapshot.blocks[0].statements[def_idx + 1..] {
            let MirStatementKind::RuntimeCall { call, .. } = &mut reader.kind else {
                continue;
            };
            if call.intrinsic
                != radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMatMul)
            {
                continue;
            }
            for arg in &mut call.args {
                if is_unprojected_temp(arg, temp) {
                    *arg = MirOperand::Place(MirPlace::local(fresh));
                }
            }
        }
    }
    Some(snapshot)
}

// Construct a private emission snapshot for a single, straight-line elementwise
// view consumer. The original function and its caller-facing parameter type are
// never modified. A source with any other reader needs separate logical inputs.
fn elementwise_resident_view_snapshot(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<(MirFunction, MirLocalId)> {
    use radix_mir::{MirIntrinsic, read_analysis::statement_read_slots};
    let views = radix_mir::resident_view::static_resident_views(function, validation);
    let [view] = views.as_slice() else {
        return None;
    };
    let block = function.blocks.first()?;
    if function.blocks.len() != 1 {
        return None;
    }
    let source = function
        .params
        .iter()
        .find(|param| param.local == view.source)?;
    if source.mode != MirParamMode::Owned
        || function
            .params
            .iter()
            .any(|param| param.mode == MirParamMode::MutRef)
    {
        return None;
    }
    let source_slot = MirPlaceBase::Local(view.source);
    if block
        .statements
        .iter()
        .flat_map(statement_read_slots)
        .filter(|slot| *slot == source_slot)
        .count()
        != 1
        || radix_mir::read_analysis::terminator_read_slots(&block.terminator.kind)
            .contains(&source_slot)
    {
        return None;
    }
    let source_layout = validation.layouts.layout_for_type(source.ty).ok()?;
    let radix_mir::MirLayoutKind::DeviceView(source_layout) = source_layout.kind else {
        return None;
    };
    radix_mir::abi::require_kernel_device_view(source_layout, validation, true).ok()?;
    let reshape_at = block.statements.iter().position(|statement| {
        matches!(&statement.kind,
        MirStatementKind::RuntimeCall { .. } if view.is_view_statement(statement))
    })?;
    let MirStatementKind::RuntimeCall { call: reshape, .. } = &block.statements[reshape_at].kind
    else {
        return None;
    };
    let [_, MirOperand::Temp(shape)] = reshape.args.as_slice() else {
        return None;
    };
    let shape_at = block.statements.iter().position(|statement| matches!(&statement.kind,
        MirStatementKind::Construct { destination, .. } if destination.base == MirPlaceBase::Temp(*shape)))?;
    let view_ty = reshape.return_ty;
    let result_layout = validation.layouts.layout_for_type(view_ty).ok()?;
    let radix_mir::MirLayoutKind::DeviceView(result_layout) = result_layout.kind else {
        return None;
    };
    radix_mir::abi::require_kernel_device_view(result_layout, validation, true).ok()?;
    // Equal semantic cells do not imply equal physical carriers under explicit layouts.
    if source_layout.element != result_layout.element {
        return None;
    }
    let forward_at = view.local.and_then(|_| {
        block.statements.iter().position(|statement| {
            matches!(statement.kind, MirStatementKind::Assign { .. })
                && view.is_view_statement(statement)
        })
    });
    if view.local.is_some() && forward_at.is_none_or(|at| at <= reshape_at) {
        return None;
    }
    let consumer_at = block.statements.iter().position(|statement| {
        statement_read_slots(statement).contains(&view.view_slot())
            && !view.is_view_statement(statement)
    })?;
    if consumer_at <= forward_at.unwrap_or(reshape_at) {
        return None;
    }
    let MirStatementKind::RuntimeCall { call: consumer, .. } = &block.statements[consumer_at].kind
    else {
        return None;
    };
    // Carry only read-only, pointwise consumers. Fills mutate their receiver;
    // shifts and expansions interpret its coordinates rather than its flat lanes.
    let pointwise = |intrinsic: &MirIntrinsic| match intrinsic {
        MirIntrinsic::Collection(op) => {
            is_elementwise_collection_op(*op)
                && !matches!(
                    op,
                    radix_mir::MirCollectionOp::TensorFill
                        | radix_mir::MirCollectionOp::TensorShift
                        | radix_mir::MirCollectionOp::TensorExpand
                )
        }
        MirIntrinsic::TensorLift(op) => matches!(
            op,
            radix_mir::MirLiftOp::Add
                | radix_mir::MirLiftOp::Sub
                | radix_mir::MirLiftOp::Mul
                | radix_mir::MirLiftOp::Div
                | radix_mir::MirLiftOp::TrueDiv
                | radix_mir::MirLiftOp::Mod
                | radix_mir::MirLiftOp::Max
                | radix_mir::MirLiftOp::Min
                | radix_mir::MirLiftOp::Lt
                | radix_mir::MirLiftOp::Gt
                | radix_mir::MirLiftOp::LtEq
                | radix_mir::MirLiftOp::GtEq
                | radix_mir::MirLiftOp::Eq
                | radix_mir::MirLiftOp::NotEq
                | radix_mir::MirLiftOp::And
                | radix_mir::MirLiftOp::Or
                | radix_mir::MirLiftOp::Not
                | radix_mir::MirLiftOp::Select
                | radix_mir::MirLiftOp::Neg
        ),
        _ => false,
    };
    if !pointwise(&consumer.intrinsic)
        || block
            .statements
            .iter()
            .enumerate()
            .any(|(index, statement)| {
                index != reshape_at
                    && matches!(&statement.kind,
            MirStatementKind::RuntimeCall { call, .. } if !pointwise(&call.intrinsic))
            })
    {
        return None;
    }
    let mut snapshot = function.clone();
    snapshot
        .params
        .iter_mut()
        .find(|param| param.local == view.source)?
        .ty = view_ty;
    snapshot
        .locals
        .iter_mut()
        .find(|local| local.id == view.source)?
        .ty = view_ty;
    for statement in &mut snapshot.blocks[0].statements {
        if view.is_view_statement(statement) {
            continue;
        }
        if let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind {
            for arg in &mut call.args {
                if view.is_view_operand(arg) {
                    *arg = MirOperand::Place(MirPlace::local(view.source));
                }
            }
        }
    }
    snapshot.blocks[0].statements = snapshot.blocks[0]
        .statements
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            *index != shape_at && *index != reshape_at && Some(*index) != forward_at
        })
        .map(|(_, statement)| statement.clone())
        .collect();
    Some((snapshot, view.source))
}

/// Whether `op` is a recipe whose launch a consumer may own as a bare operation.
fn is_splittable_recipe(op: radix_mir::MirCollectionOp) -> bool {
    use radix_mir::MirCollectionOp as Op;
    matches!(
        op,
        Op::TensorMatMul
            | Op::TensorTranspose
            | Op::TensorSoftmax
            | Op::TensorCausalMaskedSoftmax
            | Op::TensorRmsNorm
            | Op::TensorLayerNorm
            // The indexed row recipes write only their own result. In a gather companion,
            // the cotangent fill after the replayed gather must launch separately.
            | Op::TensorGather
            | Op::TensorScatterAdd
    )
}

/// Scalar reductions that can be separated from a tensor-valued continuation.
fn is_scalar_reduction(op: radix_mir::MirCollectionOp) -> bool {
    matches!(
        op,
        radix_mir::MirCollectionOp::Sum
            | radix_mir::MirCollectionOp::TensorMean
            | radix_mir::MirCollectionOp::TensorMax
            | radix_mir::MirCollectionOp::TensorMin
    )
}

/// Whether `op` is a row operation, whose recipe loads its input from one buffer and therefore
/// cannot carry a computed prefix.
fn is_row_recipe(op: radix_mir::MirCollectionOp) -> bool {
    use radix_mir::MirCollectionOp as Op;
    matches!(
        op,
        Op::TensorSoftmax | Op::TensorCausalMaskedSoftmax | Op::TensorRmsNorm | Op::TensorLayerNorm
    )
}

fn is_isolated_recipe(op: radix_mir::MirCollectionOp) -> bool {
    crate::indexed::is_indexed_op(op)
        || matches!(
            op,
            radix_mir::MirCollectionOp::TensorCruxEntropiaInteger
                | radix_mir::MirCollectionOp::TensorCruxEntropiaIntegerVjp
                | radix_mir::MirCollectionOp::TensorLogSumExp
                | radix_mir::MirCollectionOp::TensorLogSumExpVjp
        )
}

/// A statement that only moves a value (an operand into a place): it carries no computation, so
/// it stays with the group it is in.
fn is_plain_move(statement: &MirStatement) -> bool {
    matches!(
        &statement.kind,
        MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Operand(_))
    )
}

/// [`decompose_kernel_function_with_options`], optionally keeping a recipe operation bare.
///
/// With `split_recipes`, an operation selected by [`is_splittable_recipe`] owns its
/// group alone with the moves around it: the computation that follows it (a fused epilogue) opens
/// its own elementwise group, which reads the recipe's result from the buffer the recipe's group
/// exposes, and the computation of a lineage-free prefix before such an operation closes
/// into its own group. The one additive-mask prefix of masked softmax remains part of its plan.
/// Only a consumer that launches those bare operations (the KIR recipes) may ask for it; without it
/// the fused forms keep their single group, as every other consumer expects — except that a row
/// operation's group always closes before a computed prefix that its recipe cannot load, because
/// the fused form would silently drop that computation.
///
/// # Errors
///
/// As [`decompose_kernel_function_with_limit`].
pub fn decompose_kernel_function_split(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
    resident_transposes: bool,
    split_recipes: bool,
) -> Result<KernelDecomposition, PlanMappingError> {
    decompose_kernel_function_split_with_boundaries(
        function,
        validation,
        limit,
        resident_transposes,
        true,
        split_recipes,
        &BTreeSet::new(),
    )
}

/// [`decompose_kernel_function_split`] with statement indices that must open a group of their
/// own: a materialized pointwise consumer reads its producer's published buffer instead of
/// sharing the producer's stage.
pub fn decompose_kernel_function_split_with_boundaries(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
    resident_transposes: bool,
    recognizes_permute_swap: bool,
    split_recipes: bool,
    forced_boundaries: &BTreeSet<usize>,
) -> Result<KernelDecomposition, PlanMappingError> {
    // Ignore source inputs and current-group definitions: only reads from already closed
    // producers can require a new group boundary. Temps carry lineage for call/forward pairs.
    fn cross_reads(
        statement: &MirStatement,
        current_writes: &BTreeSet<MirLocalId>,
        current_temp_defs: &BTreeSet<MirTempId>,
        lineage_of_local: &BTreeMap<MirLocalId, usize>,
        lineage_of_temp: &BTreeMap<MirTempId, usize>,
    ) -> BTreeSet<usize> {
        let mut cross = BTreeSet::new();
        for local in radix_mir::read_analysis::statement_read_locals(statement) {
            if current_writes.contains(&local) {
                continue;
            }
            if let Some(lineage) = lineage_of_local.get(&local) {
                cross.insert(*lineage);
            }
        }
        let (_, referenced) = statement_temp_sets(statement);
        for temp in referenced {
            if current_temp_defs.contains(&temp) {
                continue;
            }
            if let Some(lineage) = lineage_of_temp.get(&temp) {
                cross.insert(*lineage);
            }
        }
        cross
    }

    // Keep lineage publication and all open-slice state resets together: a partial close would
    // make subsequent reads appear to depend on a still-open producer.
    #[allow(clippy::too_many_arguments)]
    fn close_current(
        slices: &mut Vec<Vec<usize>>,
        current: &mut Vec<usize>,
        current_writes: &mut BTreeSet<MirLocalId>,
        current_temp_defs: &mut BTreeSet<MirTempId>,
        current_lineage: &mut BTreeSet<usize>,
        current_has_recipe: &mut bool,
        lineage_of_local: &mut BTreeMap<MirLocalId, usize>,
        lineage_of_temp: &mut BTreeMap<MirTempId, usize>,
    ) {
        let closed = slices.len();
        for local in current_writes.iter() {
            lineage_of_local.insert(*local, closed);
        }
        for temp in current_temp_defs.iter() {
            lineage_of_temp.insert(*temp, closed);
        }
        slices.push(std::mem::take(current));
        current_lineage.clear();
        current_writes.clear();
        current_temp_defs.clear();
        *current_has_recipe = false;
    }

    // Locals and temps have separate namespaces, but writes in either hide earlier lineage
    // until the group closes. This keeps a recipe call and its local forward in the same group.
    fn record_writes(
        statement: &MirStatement,
        current_writes: &mut BTreeSet<MirLocalId>,
        current_temp_defs: &mut BTreeSet<MirTempId>,
    ) {
        if let Some(local) = radix_mir::read_analysis::statement_destination(statement) {
            current_writes.insert(local);
        }
        let (defined, _) = statement_temp_sets(statement);
        current_temp_defs.extend(defined);
    }

    if let Some((snapshot, source)) = elementwise_resident_view_snapshot(function, validation) {
        let mut decomposition = decompose_kernel_function_split_with_boundaries(
            &snapshot,
            validation,
            limit,
            resident_transposes,
            recognizes_permute_swap,
            split_recipes,
            &BTreeSet::new(),
        )?;
        decomposition.expanded_source = Some(Box::new(snapshot));
        decomposition.resident_view_source = Some(source);
        return Ok(decomposition);
    }

    // Expansion must precede lineage analysis: different static iterations need distinct local
    // identities, rather than overwriting a single apparent producer at every loop visit.
    if function.blocks.len() != 1 {
        let expanded = range::expand(function, validation)?;
        let mut decomposition = decompose_kernel_function_split_with_boundaries(
            &expanded,
            validation,
            limit,
            resident_transposes,
            recognizes_permute_swap,
            split_recipes,
            &BTreeSet::new(),
        )?;
        decomposition.expanded_source = Some(Box::new(expanded));
        return Ok(decomposition);
    }
    let block = &function.blocks[0];

    // Subchain buffer identities are local-based. Promote a permutation temporary
    // that directly feeds another recipe before splitting, using the same
    // versioned straight-line snapshot as static control-flow expansion.
    let permute_temp_feeds_recipe = block.statements.iter().any(|statement| {
        let MirStatementKind::RuntimeCall {
            destination: Some(MirPlace { base: MirPlaceBase::Temp(temp), projections, .. }),
            call,
        } = &statement.kind else {
            return false;
        };
        projections.is_empty()
            && matches!(call.intrinsic, radix_mir::MirIntrinsic::TensorPermute(_))
            && block.statements.iter().any(|reader| {
                matches!(&reader.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, radix_mir::MirIntrinsic::Collection(_) | radix_mir::MirIntrinsic::TensorPermute(_))
                            && call.args.iter().any(|arg| match arg {
                                MirOperand::Temp(id) => id == temp,
                                MirOperand::Place(place) => place.projections.is_empty()
                                    && place.base == MirPlaceBase::Temp(*temp),
                                _ => false,
                            }))
            })
    });
    let shared_product_widening =
        crate::product_recipe::has_shared_product_widening(function, validation.types.as_table());
    let needs_shared_snapshot = shared_product_widening
        && block.statements.iter().any(|statement| {
            matches!(
                radix_mir::read_analysis::statement_destination_place(statement),
                Some(MirPlace {
                    base: MirPlaceBase::Temp(_),
                    ..
                })
            )
        });
    if needs_shared_snapshot {
        let expanded = range::expand(function, validation)?;
        let mut decomposition = decompose_kernel_function_split_with_boundaries(
            &expanded,
            validation,
            limit,
            resident_transposes,
            recognizes_permute_swap,
            split_recipes,
            &BTreeSet::new(),
        )?;
        decomposition.expanded_source = Some(Box::new(expanded));
        return Ok(decomposition);
    }
    if permute_temp_feeds_recipe && let Ok(expanded) = range::expand(function, validation) {
        let mut decomposition = decompose_kernel_function_split_with_boundaries(
            &expanded,
            validation,
            limit,
            resident_transposes,
            recognizes_permute_swap,
            split_recipes,
            &BTreeSet::new(),
        )?;
        decomposition.expanded_source = Some(Box::new(expanded));
        return Ok(decomposition);
    }
    if let Some(snapshot) = promote_inline_left_transpose_temps(
        function,
        validation,
        resident_transposes,
        recognizes_permute_swap,
    ) {
        let mut decomposition = decompose_kernel_function_split_with_boundaries(
            &snapshot,
            validation,
            limit,
            resident_transposes,
            recognizes_permute_swap,
            split_recipes,
            &BTreeSet::new(),
        )?;
        decomposition.expanded_source = Some(Box::new(snapshot));
        return Ok(decomposition);
    }

    // Track producer lineage separately from source adjacency. A new lineage can require an
    // elementwise join group instead of fusion into a recipe that happens to precede it.
    let mut slices: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_has_recipe = false;
    let mut current_lineage: BTreeSet<usize> = BTreeSet::new();
    let mut current_writes: BTreeSet<MirLocalId> = BTreeSet::new();
    let mut current_temp_defs: BTreeSet<MirTempId> = BTreeSet::new();
    let mut lineage_of_local: BTreeMap<MirLocalId, usize> = BTreeMap::new();
    let mut lineage_of_temp: BTreeMap<MirTempId, usize> = BTreeMap::new();

    // Match by base so both local- and temp-return tuple assembly share the output-boundary rule.
    let returned_base: Option<MirPlaceBase> = match &block.terminator.kind {
        MirTerminatorKind::Return(Some(MirOperand::Place(place))) => Some(place.base.clone()),
        MirTerminatorKind::Return(Some(MirOperand::Temp(temp))) => Some(MirPlaceBase::Temp(*temp)),
        _ => None,
    };
    let is_return_assembly = |statement: &MirStatement| -> bool {
        matches!(
            statement.kind,
            MirStatementKind::Construct {
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ..
                },
                ..
            }
        ) && matches!(
            statement.kind,
            MirStatementKind::Construct { ref destination, .. }
            if Some(&destination.base) == returned_base.as_ref()
        )
    };

    // A recipe closes any recipe-bearing or lineage-carrying group. A lineage-free prefix can
    // still fuse into its first recipe. Elementwise statements with new producer reads open a
    // join unless the open group is already a join, in which case it absorbs the extra lineage.
    // Returned tuple assembly is handled separately because it defines the ABI output boundary.
    // A resident transpose is its product's out-major right operand, not a recipe of its own:
    // it opens the product's group the way the product would, and the product then joins it.
    let residents = active_resident_transposes(
        function,
        block,
        validation,
        resident_transposes,
        recognizes_permute_swap,
    );
    // Whether the open group holds computation (not only moves and constants): a lineage-free
    // prefix that a product must not absorb when recipes are split.
    let group_computes = |current: &[usize]| {
        current.iter().any(|&at| {
            let held = &block.statements[at];
            !is_plain_move(held)
                && radix_mir::collection_ops::statement_collection_op(held)
                    .is_none_or(|op| !is_recipe_op(op))
        })
    };
    // An `assert` is a control check, not a value prefix. A row recipe keeps a leading guard in
    // its own group so the prelaunch-companion recognizer can skip it and the literal constants
    // it precedes (the row epsilon) stay in the row slice.
    let group_computes_before_row = |current: &[usize]| {
        current.iter().any(|&at| {
            let held = &block.statements[at];
            !is_plain_move(held)
                && !matches!(
                    &held.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, radix_mir::MirIntrinsic::Assert)
                )
                && radix_mir::collection_ops::statement_collection_op(held)
                    .is_none_or(|op| !is_recipe_op(op))
        })
    };
    // The shaped widenings that feed one matrix product and nothing else:
    // `src ↠ f32` emits nothing once the product reads the narrow buffer in
    // their place. A widening anything else reads, or one the classes cannot
    // apply as they load, keeps its own stage.
    let riding_widenings =
        crate::product_recipe::riding_widenings(function, validation.types.as_table());
    let split_recipes = split_recipes || shared_product_widening;
    let rides_product = |statement: &MirStatement| {
        crate::product_recipe::resident_widening(statement).is_some_and(|(base, _)| {
            crate::product_recipe::slot_of_place(&MirPlace {
                base,
                projections: Vec::new(),
            })
            .is_some_and(|slot| riding_widenings.contains_key(&slot))
        })
    };
    // Whether the open group holds computation other than such a widening
    // riding its product: a product must not absorb any other prefix.
    let group_computes_before_product = |current: &[usize]| {
        current.iter().any(|&at| {
            let held = &block.statements[at];
            !is_plain_move(held)
                && !rides_product(held)
                && radix_mir::collection_ops::statement_collection_op(held)
                    .is_none_or(|op| !is_recipe_op(op))
        })
    };
    // The recipe op the open group holds, when a split-able one.
    let group_recipe = |current: &[usize]| {
        current.iter().find_map(|&at| {
            let held = &block.statements[at];
            // A resident transpose is its product's operand view, not the group's recipe.
            if residents
                .iter()
                .any(|resident| resident.is_view_statement(held))
            {
                return None;
            }
            radix_mir::collection_ops::statement_collection_op(held).filter(|op| is_recipe_op(*op))
        })
    };
    // KIR's row-softmax recipe can take the additive-mask idiom as its input, with a
    // literal-scale `mul` producing the idiom's scores, but not a general elementwise
    // prefix. Keep only that exact shape fused; other producers become an upstream stage
    // whose output the row recipe reads. Resolution is the authority: a candidate whose
    // facts do not resolve (a `mul` of two buffers, a scale without a mask) fails the
    // check and stages.
    let row_keeps_mask_prefix = |current: &[usize], row_index: usize| {
        let row_statement = &block.statements[row_index];
        let MirStatementKind::RuntimeCall { call, .. } = &row_statement.kind else {
            return false;
        };
        if call.intrinsic
            != radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorSoftmax)
        {
            return false;
        }
        let Some(row_input) = call.args.first().and_then(|operand| match operand {
            MirOperand::Place(place) if place.projections.is_empty() => Some(place.base.clone()),
            MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
            _ => None,
        }) else {
            return false;
        };
        let mut additions = current.iter().copied().filter(|&at| {
            radix_mir::collection_ops::statement_collection_op(&block.statements[at])
                == Some(radix_mir::MirCollectionOp::TensorAdd)
        });
        let mut products = current.iter().copied().filter(|&at| {
            radix_mir::collection_ops::statement_collection_op(&block.statements[at])
                == Some(radix_mir::MirCollectionOp::TensorMul)
        });
        let Some(addition_at) = additions.next() else {
            return false;
        };
        if additions.next().is_some() {
            return false;
        }
        let product_at = products.next();
        if products.next().is_some()
            || current.iter().any(|&at| {
                at != addition_at && Some(at) != product_at && !is_plain_move(&block.statements[at])
            })
        {
            return false;
        }
        if radix_mir::read_analysis::statement_destination_place(&block.statements[addition_at])
            .is_none_or(|place| !place.projections.is_empty() || place.base != row_input)
        {
            return false;
        }
        if let Some(product_at) = product_at {
            // The multiply is the idiom's scaled-score producer only when the addition reads
            // its result. An unrelated live multiply must stage: folding it into the row
            // kernel would leave the recipe with an operand it cannot load.
            let Some(product_place) = radix_mir::read_analysis::statement_destination_place(
                &block.statements[product_at],
            ) else {
                return false;
            };
            if !product_place.projections.is_empty() {
                return false;
            }
            let MirStatementKind::RuntimeCall {
                call: addition_call,
                ..
            } = &block.statements[addition_at].kind
            else {
                return false;
            };
            let scores_base = addition_call
                .args
                .first()
                .and_then(|operand| match operand {
                    MirOperand::Place(place) if place.projections.is_empty() => {
                        Some(place.base.clone())
                    }
                    MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
                    _ => None,
                });
            if scores_base != Some(product_place.base.clone()) {
                return false;
            }
        }
        let mut indices = current.to_vec();
        indices.push(row_index);
        let candidate = build_subchain_function(
            function,
            &indices,
            &[],
            false,
            false,
            None,
            &[],
            validation.types.as_table(),
        );
        matches!(
            resolve_subchain_plan(&candidate, function, validation),
            Ok(CollectionKernelPlan::RowSoftmax(plan))
                if plan.batched.as_ref().is_some_and(|batch| {
                    batch.mask.as_ref().is_some_and(|mask| {
                        product_at.is_none() || mask.scale.is_some()
                    })
                })
        )
    };
    // A store to an explicit `mut` output parameter closes the open group: each parameter's
    // kernel carries exactly its own store, and the next statement opens the next subchain.
    // The terminator return local and return-tuple fields stay exempt — the final subchain's
    // return form already binds them through the consumed-output pass.
    let mutref_params: BTreeSet<MirLocalId> = function
        .params
        .iter()
        .filter(|param| param.mode == MirParamMode::MutRef)
        .map(|param| param.local)
        .collect();
    let return_tuple_fields = source_return_tuple_fields(function).unwrap_or_default();
    let terminator_return_local =
        radix_mir::read_analysis::terminator_return_local(&block.terminator.kind);
    let product_views: BTreeMap<_, _> = block
        .statements
        .iter()
        .enumerate()
        .filter_map(|(index, statement)| {
            let chain = crate::product_view::product_view_chain(function, index)?;
            if statement_destination_is_dead(function, statement) {
                return None;
            }
            crate::product_view::resolve_product_view(function, index, &chain, validation)?;
            Some((chain.statements.start, index))
        })
        .collect();
    let mut index = 0usize;
    while index < block.statements.len() {
        let statement = &block.statements[index];
        if let Some(&product) = product_views.get(&index) {
            // Isolate the read-only chain with its consumer. The backing's producer
            // (if any) stays in an earlier group; only its original buffer crosses.
            if !current.is_empty() {
                close_current(
                    &mut slices,
                    &mut current,
                    &mut current_writes,
                    &mut current_temp_defs,
                    &mut current_lineage,
                    &mut current_has_recipe,
                    &mut lineage_of_local,
                    &mut lineage_of_temp,
                );
            }
            for at in index..=product {
                current.push(at);
                record_writes(
                    &block.statements[at],
                    &mut current_writes,
                    &mut current_temp_defs,
                );
            }
            current_has_recipe = true;
            index = product + 1;
            continue;
        }
        // A resident view call (a transpose, or the rank-2 permute swap) is its product's
        // out-major right operand, not a recipe of its own: the check runs before the
        // collection-op scan because a permute call is not a collection op. The view's
        // forwarding copy keeps its plain-move path below.
        // A shaped widening feeding the product (`src ↠ f32`) rides it the same way:
        // the product binds the narrow source and widens in the fragment load, so
        // no widened buffer is staged.
        if let Some((_, source)) = crate::product_recipe::resident_widening(statement)
            && rides_product(statement)
        {
            if current_writes.contains(&source)
                || current_has_recipe
                || !current_lineage.is_empty()
                || (split_recipes && group_computes_before_product(&current))
            {
                close_current(
                    &mut slices,
                    &mut current,
                    &mut current_writes,
                    &mut current_temp_defs,
                    &mut current_lineage,
                    &mut current_has_recipe,
                    &mut lineage_of_local,
                    &mut lineage_of_temp,
                );
            }
            current.push(index);
            record_writes(statement, &mut current_writes, &mut current_temp_defs);
            index += 1;
            continue;
        }
        if matches!(statement.kind, MirStatementKind::RuntimeCall { .. })
            && let Some(resident) = residents
                .iter()
                .find(|resident| resident.is_view_statement(statement))
        {
            // The matmul reads the source buffer, not its producing expression.
            // Materialize a computed source before grouping its view with the product,
            // unless a widening riding this group wrote it: the product then reads
            // the narrow buffer and widens as it loads.
            let rides_source = current.iter().any(|&at| {
                crate::product_recipe::resident_widening(&block.statements[at])
                    .is_some_and(|(base, _)| base == MirPlaceBase::Local(resident.source))
                    && rides_product(&block.statements[at])
            });
            if (current_writes.contains(&resident.source) && !rides_source)
                || current_has_recipe
                || !current_lineage.is_empty()
                || (split_recipes && group_computes_before_product(&current))
            {
                close_current(
                    &mut slices,
                    &mut current,
                    &mut current_writes,
                    &mut current_temp_defs,
                    &mut current_lineage,
                    &mut current_has_recipe,
                    &mut lineage_of_local,
                    &mut lineage_of_temp,
                );
            }
            current.push(index);
            record_writes(statement, &mut current_writes, &mut current_temp_defs);
            index += 1;
            continue;
        }
        if matches!(
            crate::device_program_plans::recipe_statement(statement),
            Some(crate::device_program_plans::RecipeStatement::Permute(_))
        ) {
            if !crate::device_program_plans::permute_statement_is_live(function, statement) {
                index += 1;
                continue;
            }
            // Fuse only when every forward and intermediate has one observer.
            let can_compose = current
                .iter()
                .rev()
                .find_map(|&at| {
                    let prior = &block.statements[at];
                    matches!(
                        crate::device_program_plans::recipe_statement(prior),
                        Some(crate::device_program_plans::RecipeStatement::Permute(_))
                    )
                    .then_some(prior)
                })
                .is_some_and(|prior| {
                    crate::kernel_plan::permute_chain_link(function, prior, statement)
                });
            if !can_compose
                && !current.is_empty()
                && (current_has_recipe || !current_lineage.is_empty() || group_computes(&current))
            {
                close_current(
                    &mut slices,
                    &mut current,
                    &mut current_writes,
                    &mut current_temp_defs,
                    &mut current_lineage,
                    &mut current_has_recipe,
                    &mut lineage_of_local,
                    &mut lineage_of_temp,
                );
            }
            current_has_recipe = true;
            current.push(index);
            record_writes(statement, &mut current_writes, &mut current_temp_defs);
            index += 1;
            continue;
        }
        if let Some(op) = radix_mir::collection_ops::statement_collection_op(statement) {
            if is_recipe_op(op) {
                // A recipe op whose local result is never read is treated as dead — not
                // part of the kernel semantics, and it must not force a recipe
                // boundary or a contract the live plan does not carry.
                if statement_destination_is_dead(function, statement) {
                    index += 1;
                    continue;
                }
                // A row recipe reads its input from one buffer, so the only prefix it can
                // carry is the additive-mask idiom (checked by `row_keeps_mask_prefix`).
                // Any other computation before it must be its own stage even when the
                // consumer did not ask for split recipes: keeping it in the group would
                // drop it from the emitted row kernel and compute the wrong tensor.
                let row_stages_prefix = is_row_recipe(op)
                    && group_computes_before_row(&current)
                    && !row_keeps_mask_prefix(&current, index);
                // Gather and scatter-add load materialized operands, not a computed prefix.
                let indexed_rows_stage_prefix = split_recipes
                    && matches!(
                        op,
                        radix_mir::MirCollectionOp::TensorGather
                            | radix_mir::MirCollectionOp::TensorScatterAdd
                    )
                    && group_computes(&current);
                // A reduction cannot also publish a tensor computed in its operand prefix.
                // Materialize the prefix when the continuation needs one of its values.
                let reduction_prefix_is_shared = split_recipes
                    && is_scalar_reduction(op)
                    && block.statements[index + 1..].iter().any(|later| {
                        current_writes.iter().any(|local| {
                            radix_mir::read_analysis::statement_reads_local(later, *local)
                        })
                    });
                if current_has_recipe
                    || reduction_prefix_is_shared
                    || !current_lineage.is_empty()
                    || row_stages_prefix
                    || indexed_rows_stage_prefix
                    || (is_isolated_recipe(op) && group_computes(&current))
                    || (split_recipes
                        && group_computes_before_product(&current)
                        && matches!(
                            op,
                            radix_mir::MirCollectionOp::TensorMatMul
                                | radix_mir::MirCollectionOp::TensorTranspose
                        ))
                {
                    close_current(
                        &mut slices,
                        &mut current,
                        &mut current_writes,
                        &mut current_temp_defs,
                        &mut current_lineage,
                        &mut current_has_recipe,
                        &mut lineage_of_local,
                        &mut lineage_of_temp,
                    );
                }
                current_has_recipe = true;
                current.push(index);
                record_writes(statement, &mut current_writes, &mut current_temp_defs);
                index += 1;
                continue;
            }
            if !is_elementwise_collection_op(op)
                && !crate::device_program_plans::is_pointwise_scalar_math(op)
            {
                // Reverse-AD companions retain the primal scalar result as a dead call while
                // materializing the VJP. Drop that generated-only dead loss; live cross-entropy
                // calls on ordinary kernels remain unplannable.
                if split_recipes
                    && op == radix_mir::MirCollectionOp::TensorCruxEntropia
                    && function
                        .source
                        .is_some_and(|source| source.0 & 0x8000_0000 != 0)
                    && statement_destination_is_dead(function, statement)
                {
                    index += 1;
                    continue;
                }
                return Err(crate::device_program_plans::unplanned_collection_op(op));
            }
        } else if is_return_assembly(statement) {
            // The returned tuple assembly folds into the open slice
            // by ABI contract — it is the output boundary, not a join.
            current.push(index);
            record_writes(statement, &mut current_writes, &mut current_temp_defs);
            index += 1;
            continue;
        }
        // A split recipe keeps its group to itself: the computation after it opens a group of its
        // own, which reads the recipe's result through the buffer the recipe's group exposes.
        let permute_group = current.iter().any(|&at| {
            matches!(
                crate::device_program_plans::recipe_statement(&block.statements[at]),
                Some(crate::device_program_plans::RecipeStatement::Permute(_))
            )
        });
        let isolated_group =
            permute_group || group_recipe(&current).is_some_and(is_isolated_recipe);
        let forwards_current = if let MirStatementKind::Assign { place, value } = &statement.kind {
            let source = match &value.kind {
                MirValueKind::Operand(MirOperand::Place(source))
                    if source.projections.is_empty() =>
                {
                    Some(&source.base)
                }
                MirValueKind::Operand(MirOperand::Temp(temp)) => Some(&MirPlaceBase::Temp(*temp)),
                _ => None,
            };
            place.projections.is_empty()
                && current.last().is_some_and(|&at| {
                    radix_mir::read_analysis::statement_destination_place(&block.statements[at])
                        .is_some_and(|destination| {
                            destination.projections.is_empty() && source == Some(&destination.base)
                        })
                })
        } else {
            false
        };
        // Scalar-only tails stay fused. A later tensor operation needs its own lane domain
        // and reads the reduction result through a materialized scalar buffer. A bare recipe
        // also cannot publish both a result and a separately consumed copy of it: split before
        // the copy when the source has another reader, or when the move is not a forward.
        if current_has_recipe
            && (!is_plain_move(statement)
                || (isolated_group && !forwards_current)
                || (split_recipes
                    && group_recipe(&current).is_some_and(is_splittable_recipe)
                    && (!forwards_current
                        || current_writes.iter().any(|local| {
                            radix_mir::read_analysis::statement_reads_local(statement, *local)
                                && (block.statements[index + 1..].iter().any(|later| {
                                    radix_mir::read_analysis::statement_reads_local(later, *local)
                                }) || radix_mir::read_analysis::terminator_reads_local(
                                    &block.terminator.kind,
                                    *local,
                                ))
                        }))))
            && ((split_recipes
                && group_recipe(&current).is_some_and(|op| {
                    is_splittable_recipe(op)
                        || (is_scalar_reduction(op)
                            && block.statements[index..].iter().any(|later| {
                                radix_mir::collection_ops::statement_collection_op(later)
                                    .is_some_and(is_elementwise_collection_op)
                            }))
                }))
                || isolated_group)
        {
            close_current(
                &mut slices,
                &mut current,
                &mut current_writes,
                &mut current_temp_defs,
                &mut current_lineage,
                &mut current_has_recipe,
                &mut lineage_of_local,
                &mut lineage_of_temp,
            );
        }
        // The statement is elementwise (a collection transform or plain value
        // math): fold it by its cross-reads, or open a join with its lineage.
        // A materialized pointwise consumer opens its own group and reads the
        // producer's published buffer; the producer's group closes before it.
        if forced_boundaries.contains(&index) && !current.is_empty() {
            close_current(
                &mut slices,
                &mut current,
                &mut current_writes,
                &mut current_temp_defs,
                &mut current_lineage,
                &mut current_has_recipe,
                &mut lineage_of_local,
                &mut lineage_of_temp,
            );
        }
        let cross = cross_reads(
            statement,
            &current_writes,
            &current_temp_defs,
            &lineage_of_local,
            &lineage_of_temp,
        );
        if cross.is_subset(&current_lineage) {
            // Existing producer dependencies suffice; no extra launch boundary is needed.
        } else if !current_lineage.is_empty() && !current_has_recipe {
            // An open JOIN slice absorbs a further producer lineage —
            // fan-in of any arity is one join child.
            current_lineage.extend(&cross);
        } else {
            // A recipe cannot absorb an unrelated producer's elementwise join.
            if !current.is_empty() {
                close_current(
                    &mut slices,
                    &mut current,
                    &mut current_writes,
                    &mut current_temp_defs,
                    &mut current_lineage,
                    &mut current_has_recipe,
                    &mut lineage_of_local,
                    &mut lineage_of_temp,
                );
            }
            current_has_recipe = false;
            current_lineage = cross;
        }
        current.push(index);
        record_writes(statement, &mut current_writes, &mut current_temp_defs);
        // A `mut` output-parameter store is the subchain's output boundary: close
        // immediately so a following store (its own parameter or a data-flow write)
        // cannot fold into the same slice and hit the fail-closed refusals below.
        let closes_at_output_store = radix_mir::read_analysis::statement_destination(statement)
            .is_some_and(|destination| {
                mutref_params.contains(&destination)
                    && terminator_return_local != Some(destination)
                    && !return_tuple_fields.contains(&destination)
            });
        if closes_at_output_store {
            close_current(
                &mut slices,
                &mut current,
                &mut current_writes,
                &mut current_temp_defs,
                &mut current_lineage,
                &mut current_has_recipe,
                &mut lineage_of_local,
                &mut lineage_of_temp,
            );
        }
        index += 1;
    }
    if !current.is_empty() {
        close_current(
            &mut slices,
            &mut current,
            &mut current_writes,
            &mut current_temp_defs,
            &mut current_lineage,
            &mut current_has_recipe,
            &mut lineage_of_local,
            &mut lineage_of_temp,
        );
    }

    // A stored parameter cannot also export an intermediate through its indexed ABI.
    // Separate the store from its producer when a later slice needs that producer;
    // the store and the later slice then both read the intermediate buffer.
    let mut split_stores = Vec::new();
    for (position, slice) in slices.iter().enumerate() {
        let split = slice.last().is_some_and(|&last| {
            let MirStatementKind::Assign { place, value } = &block.statements[last].kind else {
                return false;
            };
            let MirValueKind::Operand(MirOperand::Place(source)) = &value.kind else {
                return false;
            };
            let MirPlaceBase::Local(source_local) = source.base else {
                return false;
            };
            if !place.projections.is_empty() || !source.projections.is_empty() {
                return false;
            }
            // Only move a local copy fed by a local definition in this slice.
            // Parameter aliases and direct-return stores retain their existing ABI.
            let Some(dest) =
                radix_mir::read_analysis::statement_destination(&block.statements[last])
            else {
                return false;
            };
            if !mutref_params.contains(&dest)
                || terminator_return_local == Some(dest)
                || return_tuple_fields.contains(&dest)
                || function
                    .params
                    .iter()
                    .any(|param| param.local == source_local)
                || block
                    .statements
                    .iter()
                    .filter(|statement| {
                        radix_mir::read_analysis::statement_destination(statement) == Some(dest)
                    })
                    .count()
                    != 1
                || slice.iter().any(|&index| {
                    radix_mir::collection_ops::statement_collection_op(&block.statements[index])
                        .is_some_and(is_recipe_op)
                })
                || !slice[..slice.len() - 1].iter().any(|&index| {
                    radix_mir::read_analysis::statement_destination(&block.statements[index])
                        == Some(source_local)
                })
                || !slices[position + 1..].iter().flatten().any(|&later| {
                    radix_mir::read_analysis::statement_reads_local(
                        &block.statements[later],
                        source_local,
                    )
                })
            {
                return false;
            }
            // A value ID is scoped to its defining synthetic body. The copied
            // store can move only when its result is not used by the suffix.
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
            let mut uses = ValueUse {
                id: value.id,
                found: false,
            };
            use radix_mir::visit::MirVisitor;
            for statement in &block.statements[last + 1..] {
                uses.visit_stmt(statement);
            }
            uses.visit_terminator(&block.terminator);
            !uses.found
        });
        if split && slice.len() > 1 {
            split_stores.push(slice[..slice.len() - 1].to_vec());
            split_stores.push(slice[slice.len() - 1..].to_vec());
        } else {
            split_stores.push(slice.clone());
        }
    }
    let slices = split_stores;

    // Constant sinking must precede budget splitting: otherwise a shared broadcast constant
    // becomes an artificial cross-group buffer. The budget helper handles only the remaining
    // single-group elementwise case; signature synthesis still gates other group shapes.
    let slices = sink_constant_statements(function, block, slices);
    let slices = split_oversized_elementwise_body(function, block, slices, validation, limit)?;

    // The explicit output parameter each subchain stores into (fails closed
    // when a store to an output parameter has no kernel to carry it).
    let output_params = explicit_output_params(function, block, &slices)?;
    // Consecutive independent stores of one domain become one two-output slice.
    let (slices, output_params, extra_output_params) =
        fuse_adjacent_output_stores(function, block, slices, output_params, validation);

    // Build the subchains. `written` records each subchain's produced
    // locals so the data-flow edges can be derived. The subchains preserve
    // the source local tables, so `inputs` (each subchain's external reads,
    // its synthetic params) and `recipe_results` (each subchain's recipe
    // destination) can be derived for the consumed-output pass below.
    let mut subchains: Vec<KernelSubchain> = Vec::new();
    let mut written_by: Vec<BTreeSet<MirLocalId>> = Vec::new();
    let mut inputs_by: Vec<BTreeSet<MirLocalId>> = Vec::new();
    let mut recipe_results: Vec<Option<MirLocalId>> = Vec::new();
    for (position, indices) in slices.iter().enumerate() {
        let is_last = position + 1 == slices.len();
        // The final subchain needs the indexed-view reading unless its
        // existing emission surface already binds the output parameter: a
        // parameter the function RETURNS is the last subchain's output (the
        // consumed-output pass), and a recipe result forwarded straight into
        // the parameter (`out ⇇ a.matmul(b)`) is the contract output. Any other
        // store — a fused tail behind a recipe, an elementwise body, a recipe
        // result copied in through a stage local — is a statement the
        // contract-shaped surface cannot bind: it names the recipe result
        // local as the output and leaves the parameter unwritten.
        let extra_outputs = &extra_output_params[position];
        let initial_subchain = build_subchain_function(
            function,
            indices,
            &[],
            is_last,
            false,
            None,
            extra_outputs,
            validation.types.as_table(),
        );
        let subchain_output_param = output_params[position].filter(|&output| {
            radix_mir::read_analysis::terminator_return_local(&block.terminator.kind)
                != Some(output)
                && !crate::device_program_plans::recipe_result_is_param(&initial_subchain, output)
        });
        let mut synthetic = initial_subchain;
        if subchain_output_param.is_some() {
            synthetic = build_subchain_function(
                function,
                indices,
                &[],
                is_last,
                false,
                subchain_output_param,
                extra_outputs,
                validation.types.as_table(),
            );
        }
        // The dead filter resolves reads against the source function
        // (the subchain's produced local is consumed by a later subchain,
        // invisible inside the slice itself).
        let plan = resolve_subchain_plan(&synthetic, function, validation)?;
        crate::kernel_plan::confirm_packed_admission(&synthetic, &plan)
            .map_err(|error| PlanMappingError::mapping(error.to_string()))?;
        // Additive payload: a legal elementwise-only subchain carries the
        // expression plan. Recipe classification stays
        // `resolve_subchain_plan` / `kernel_plan/` — this never re-derives
        // it, and a typed `ElementwiseBarrierError` leaves the collection plan
        // as payload-less `Elementwise` (existing gates stay closed). The
        // elementwise planning synthetic is rebuilt with the join child's
        // product-return so the planner's liveness sees the
        // cross-kernel read.
        let elementwise_plan = match &plan {
            CollectionKernelPlan::Elementwise => {
                synthetic = build_subchain_function(
                    function,
                    indices,
                    &[],
                    is_last,
                    true,
                    subchain_output_param,
                    extra_outputs,
                    validation.types.as_table(),
                );
                match plan_elementwise(&synthetic, validation) {
                    Ok(elementwise) => Some(elementwise),
                    Err(
                        err
                        @ crate::elementwise_plan::ElementwiseBarrierError::UnsupportedElement {
                            reason,
                            ..
                        },
                    ) => {
                        return Err(
                            PlanMappingError::mapping(err.to_string()).with_arg("reason", reason)
                        );
                    }
                    Err(_) => None,
                }
            }
            _ => None,
        };
        let produced = indices.iter().rev().find_map(|&index| {
            radix_mir::read_analysis::statement_destination(&block.statements[index])
        });
        let written: BTreeSet<MirLocalId> = indices
            .iter()
            .filter_map(|&index| {
                radix_mir::read_analysis::statement_destination(&block.statements[index])
            })
            .collect();
        let inputs: BTreeSet<MirLocalId> =
            synthetic.params.iter().map(|param| param.local).collect();
        // The recipe that opened this subchain (the plan's result local). A
        // resident transpose is its product's operand view, not the group's
        // recipe — the same exclusion the slice scan makes — so a group whose
        // first recipe-op statement is the view names the product that reads
        // it. Naming the view would bind it as the subchain's primary output
        // (a storage buffer the product kernel never writes) while the real
        // product result fell into `extra_outputs`, which the product recipe
        // refuses as windowed outputs.
        let recipe_result = indices.iter().rev().find_map(|&index| {
            let statement = &block.statements[index];
            if residents
                .iter()
                .any(|resident| resident.is_view_statement(statement))
            {
                return None;
            }
            if crate::device_program_plans::recipe_statement(statement).is_some() {
                radix_mir::read_analysis::statement_destination(statement)
            } else {
                None
            }
        });

        // Dependency edges use every written local, not just the recorded last destination.
        let mut consumes = Vec::new();
        for (prior, prior_written) in written_by.iter().enumerate() {
            if prior_written.iter().any(|local| inputs.contains(local)) {
                consumes.push(prior);
            }
        }

        written_by.push(written);
        inputs_by.push(inputs);
        recipe_results.push(recipe_result);
        subchains.push(KernelSubchain {
            statements: indices.clone(),
            plan,
            elementwise_plan,
            consumes,
            produced,
            outputs: Vec::new(),
            output_param: subchain_output_param,
            extra_output_params: extra_outputs.clone(),
        });
    }

    // Walk backward so every intermediate group sees the union of later external inputs.
    // Exposing all consumed writes, not just the recipe result, gives a folded elementwise
    // value its own buffer when a later group reads it. The final group uses the source return
    // local or the tuple fields it writes; the tuple aggregate itself is not a device resource.
    let return_tuple_fields = source_return_tuple_fields(function);
    let mut later_inputs: BTreeSet<MirLocalId> = BTreeSet::new();
    for position in (0..subchains.len()).rev() {
        let written = &written_by[position];
        // A subchain that stores an output parameter is that parameter's indexed-view kernel,
        // with one output slot: it cannot also hand a later subchain another value it writes.
        if let Some(output) = subchains[position].output_param
            && let Some(shared) = written.iter().find(|local| {
                **local != output
                    && !subchains[position].extra_output_params.contains(local)
                    && later_inputs.contains(local)
            })
        {
            return Err(PlanMappingError::mapping(format!(
                "device function body stores to its output parameter local {} in subchain \
                 {position} of {}, which also produces local {} for a later subchain; a subchain \
                 kernel that stores an output parameter has no second output",
                output.0,
                subchains.len(),
                shared.0
            )));
        }
        let mut outputs: Vec<MirLocalId> = Vec::new();
        if position + 1 == subchains.len() {
            if let Some(fields) = &return_tuple_fields {
                // A tuple-return last subchain exposes the return-tuple
                // fields it writes (in full-tuple index order) as its output
                // set. The return-tuple LOCAL itself is never a kernel output
                // — the ABI flattens tuple returns into per-field device-view
                // outputs, and a nested tuple element (the return-tuple local
                // as an output) would fail the indexed-kernel device-view law.
                // Every gradient slot's producer resolution
                // (`producer_position`) then lands on a distinct kernel output
                // buffer (the train_step reads alias the field buffers).
                for &field in fields {
                    if written.contains(&field) {
                        outputs.push(field);
                    }
                }
            } else if let Some(return_local) =
                radix_mir::read_analysis::terminator_return_local(&block.terminator.kind)
            {
                // A scalar-return last subchain keeps the source return local.
                if written.contains(&return_local) {
                    outputs.push(return_local);
                }
            }
        } else {
            // Primary: the recipe result stays the subchain's output even
            // when a later subchain never reads it (the contract output).
            if let Some(primary) = recipe_results[position] {
                outputs.push(primary);
            }
            // Additional: written locals a later subchain reads, by
            // ascending local id (deterministic; the recipe result, when
            // also consumed later, is already the primary).
            for &local in written {
                if later_inputs.contains(&local) && !outputs.contains(&local) {
                    outputs.push(local);
                }
            }
        }
        subchains[position].outputs = outputs;
        later_inputs.extend(inputs_by[position].iter().copied());
    }

    Ok(KernelDecomposition {
        subchains,
        expanded_source: None,
        resident_view_source: None,
    })
}

/// Split only a single elementwise group when its whole-function buffer count exceeds `limit`.
///
/// Counts non-vacuum parameters plus tuple fields (or one non-tuple output). Recipe-bearing and
/// already-multigroup bodies pass through unchanged. The oversized case requires a recognized
/// return-tuple construction and at least one written field.
///
/// The pre-field and field-writing ranges are split separately so the synthetic output ordering
/// remains compatible with caller tuple-slot aliasing. Temp call/forward pairs must stay
/// together. Each intermediate cut exposes later-read, buffer-representable locals; multi-field
/// sources need at least two such outputs to avoid an ambiguous single-output tuple ABI. The last
/// group keeps the source return assembly and accounts for the full return-tuple output count.
///
/// # Errors
///
/// Returns [`PlanMappingError`] for an unrecognized tuple return, no written field, a non-field
/// local write in the field range (except tuple construction), no fitting cut, or exhaustion of
/// the 25-candidate search window. This is a bounded greedy search, not an optimal partitioner.
fn split_oversized_elementwise_body(
    function: &MirFunction,
    block: &MirBlock,
    slices: Vec<Vec<usize>>,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
) -> Result<Vec<Vec<usize>>, PlanMappingError> {
    // Only the single-slice elementwise-only shape splits: a recipe-bearing
    // slice resolves contract-shaped signatures (smaller counts) and the
    // whole-function budget gate only routes an oversized ELEMENTWISE body
    // to the decomposition path.
    if slices.len() != 1 {
        return Ok(slices);
    }
    let indices = slices[0].clone();
    if indices.iter().any(|&index| {
        matches!(
            radix_mir::collection_ops::statement_collection_op(&block.statements[index]),
            Some(op) if is_recipe_op(op)
        )
    }) {
        return Ok(slices);
    }

    // The whole-body storage-buffer count — the same shape the faber /
    // emitters build (every non-vacuum param is an input; a tuple return
    // binds one output per tuple element, a scalar return one buffer) —
    // decides whether a split is needed at all. Computed from the typed
    // facts directly (the ABI synthesis applies target-entry storage
    // admission, which test fixtures with host-owned tensors do not meet).
    let input_count = function
        .params
        .iter()
        .filter(|param| !radix_mir::abi::is_vacuum(param.ty, validation))
        .count();
    let output_count = match validation.types.get(function.return_ty.semantic_id()) {
        Type::Tuple(elements) if !elements.is_empty() => elements.len(),
        _ => 1,
    };
    let whole_count = input_count + output_count;
    let limit_phrase = limit.binding_limit_phrase();
    if limit.admits(whole_count) {
        return Ok(slices);
    }

    let n = indices.len();
    // The return-tuple field locals in full-tuple order (local- or
    // temp-return forms both resolve; `None` when the source does not
    // return an ordered plain-local tuple).
    let Some(fields) = return_tuple_field_locals(function) else {
        return Err(PlanMappingError::mapping(format!(
            "elementwise body storage-buffer count {whole_count} exceeds the \
             {limit_phrase} and the body \
             does not return an ordered plain-local tuple the split can preserve"
        )));
    };
    let field_set: BTreeSet<MirLocalId> = fields.iter().copied().collect();

    // Per-statement written local, read locals, and the temps a cut must
    // not separate from their defining call.
    let written_at: Vec<Option<MirLocalId>> = indices
        .iter()
        .map(|&index| radix_mir::read_analysis::statement_destination(&block.statements[index]))
        .collect();
    let reads_at: Vec<Vec<MirLocalId>> = indices
        .iter()
        .map(|&index| {
            let mut read =
                radix_mir::read_analysis::statement_read_locals(&block.statements[index]);
            read.sort_unstable();
            read.dedup();
            read
        })
        .collect();
    let (temps_defined_at, temps_referenced_at): (
        Vec<BTreeSet<MirTempId>>,
        Vec<BTreeSet<MirTempId>>,
    ) = indices
        .iter()
        .map(|&index| statement_temp_sets(&block.statements[index]))
        .collect();

    // Cache suffix facts so candidate checks reuse sets instead of rescanning statements.
    // Set intersections and cloning still cost work proportional to the stored IDs.
    let mut suffix_reads = vec![BTreeSet::new(); n + 1];
    let mut suffix_written = vec![BTreeSet::new(); n + 1];
    let mut suffix_params = vec![BTreeSet::new(); n + 1];
    let mut suffix_temp_references = vec![BTreeSet::new(); n + 1];
    // Destination slots are empty and written once here: `clone_from` cannot
    // borrow the same Vec through IndexMut and has no allocation to reuse.
    #[allow(clippy::assigning_clones)]
    for i in (0..n).rev() {
        suffix_reads[i] = suffix_reads[i + 1].clone();
        suffix_reads[i].extend(reads_at[i].iter().copied());

        suffix_written[i] = suffix_written[i + 1].clone();
        if let Some(local) = written_at[i] {
            suffix_written[i].insert(local);
        }
        suffix_params[i] = suffix_params[i + 1].clone();
        suffix_params[i].extend(reads_at[i].iter().copied());
        suffix_params[i].retain(|local| !suffix_written[i].contains(local));

        suffix_temp_references[i] = suffix_temp_references[i + 1].clone();
        suffix_temp_references[i].extend(temps_referenced_at[i].iter().copied());
    }

    // The first field-writing statement. The statements before it are the
    // "pre" range; the statements from it onward are the field range (field
    // writers grouped in order, with the return assembly at the tail).
    let Some(first_field_raw) = written_at
        .iter()
        .position(|written| written.is_some_and(|local| field_set.contains(&local)))
    else {
        return Err(PlanMappingError::mapping(format!(
            "elementwise body storage-buffer count {whole_count} exceeds the \
             {limit_phrase} and the body \
             writes none of its return-tuple fields (the split cannot preserve \
             the result-tuple output semantics)"
        )));
    };
    // Backtrack the boundary to include the temp-producing calls of the
    // field writers (the real lowering's call-then-forward pairs must stay
    // together: a temp defined in the pre range and referenced by a field
    // writer in the field range would make every pre-range cut invalid).
    let mut first_field = first_field_raw;
    for (position, defined_at) in temps_defined_at[..first_field_raw].iter().enumerate() {
        for &temp in defined_at {
            if suffix_temp_references[first_field_raw].contains(&temp) {
                first_field = first_field.min(position);
            }
        }
    }

    // The pre range must be entirely before the first field writer, and the
    // field range's LOCAL-destination statements must be return-tuple field
    // writers or the return assembly (the tuple Construct). Temp-writing
    // collection calls (the real lowering's call-then-forward pairs) write
    // no local and contribute no output ordering, so they are free.
    for (position, &index) in indices.iter().enumerate().skip(first_field) {
        let Some(written) = written_at[position] else {
            continue;
        };
        if field_set.contains(&written) {
            continue;
        }
        let is_return_assembly = matches!(
            block.statements[index].kind,
            MirStatementKind::Construct {
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ..
                },
                ..
            }
        );
        if !is_return_assembly {
            return Err(PlanMappingError::mapping(format!(
                "elementwise body storage-buffer count {whole_count} exceeds the \
                 {limit_phrase} and a \
                 statement after the first return-tuple field writer writes a \
                 non-field local outside the return assembly (the split cannot \
                 group the result-tuple output slots)"
            )));
        }
    }

    // The intermediate-slice validity predicate: the range [start..end)
    // fits the budget, exposes at least the minimum consumed-output count,
    // carries no non-kernel-surface consumed local, and never separates a
    // temp definition from its forward. The range state is maintained by
    // the descending candidate scan below.
    let intermediate_valid = |params: &BTreeSet<MirLocalId>,
                              written: &BTreeSet<MirLocalId>,
                              defined: &BTreeSet<MirTempId>,
                              referenced: &BTreeSet<MirTempId>,
                              end: usize|
     -> bool {
        if !referenced.is_subset(defined)
            || defined
                .iter()
                .any(|temp| suffix_temp_references[end].contains(temp))
        {
            return false;
        }
        let consumed: BTreeSet<MirLocalId> =
            written.intersection(&suffix_reads[end]).copied().collect();
        let consumed_count = consumed.len();
        if consumed_count == 0 {
            return false;
        }
        // Require a multi-output intermediate for a multi-field source so it takes the explicit
        // output-set tuple path, rather than retaining the source's full-tuple ABI posture.
        if fields.len() > 1 && consumed_count < 2 {
            return false;
        }
        if params.len() + consumed_count > limit.max_storage_buffers {
            return false;
        }
        // Every consumed local must bind as a kernel buffer (a shape list
        // or vacua seed cut across a boundary would fail the signature).
        consumed.iter().all(|&local| {
            radix_mir::local_ty::local_ty(function, local)
                .is_some_and(|ty| data_flow_element_ty_and_count(ty, validation).is_ok())
        })
    };

    // The LAST-sub-slice validity for the FIELD range: [start..n) keeps the
    // source return assembly, so its signature carries the FULL result-tuple
    // output count and it must write at least one return-tuple field (the
    // caller's result-tuple output slots alias only the params its own
    // update statements read).
    let last_field_valid = |start: usize| -> bool {
        let fields_written = suffix_written[start].intersection(&field_set).count();
        fields_written >= 1
            && suffix_params[start].len() + fields.len() <= limit.max_storage_buffers
    };

    // Split the statement stream: the pre range (before the first field
    // writer) and the field range (from it onward) are split independently,
    // greedily closing the largest valid intermediate prefix at each step.
    // A sub-slice never crosses the pre/field boundary (a mixed subchain's
    // output-set tuple indices would misalign with the full result-tuple
    // indices the caller's output slots alias), and a cut always leaves at
    // least one return-tuple field writer for the last sub-slice (whose
    // signature keeps the FULL result-tuple output count and must write at
    // least one field for the caller's alias to fire).
    let field_positions: Vec<usize> = (first_field..n)
        .filter(|&index| written_at[index].is_some_and(|local| field_set.contains(&local)))
        .collect();
    let Some(&last_field_position) = field_positions.last() else {
        return Err(PlanMappingError::mapping(format!(
            "elementwise body storage-buffer count {whole_count} exceeds the \
             {limit_phrase} and the body \
             writes none of its return-tuple fields (the split cannot preserve \
             the result-tuple output semantics)"
        )));
    };

    let pre_window_states = split_window_states(
        first_field,
        &written_at,
        &reads_at,
        &temps_defined_at,
        &temps_referenced_at,
    );
    let field_window_states = split_window_states(
        last_field_position,
        &written_at,
        &reads_at,
        &temps_defined_at,
        &temps_referenced_at,
    );

    let mut split: Vec<Vec<usize>> = Vec::new();
    let mut start = 0;
    while start < n {
        // The field range's tail [start..n) forms the function's LAST
        // sub-slice when it fits the budget and writes at least one field.
        if start >= first_field && last_field_valid(start) {
            split.push(indices[start..n].to_vec());
            return Ok(split);
        }
        // The largest valid intermediate prefix [start..end): never crosses
        // the pre/field boundary, and always leaves at least one
        // field-writing statement for the last sub-slice.
        let max_end = if start < first_field {
            first_field
        } else {
            last_field_position
        };
        let mut end = max_end.min(n.saturating_sub(1));
        let mut best: Option<usize> = None;
        let mut candidate_count = 0;
        let mut candidate_state = SplitRangeState::default();
        if end > start {
            candidate_state = if start < first_field {
                pre_window_states[start].clone()
            } else {
                field_window_states[start].clone()
            };
        }
        while end > start {
            candidate_count += 1;
            if candidate_count > PD18_MAX_CANDIDATES {
                return Err(PlanMappingError::mapping(
                    "elementwise split candidate window exceeded (maximum 25 candidate ends)",
                ));
            }
            if intermediate_valid(
                &candidate_state.params,
                &candidate_state.written,
                &candidate_state.defined,
                &candidate_state.referenced,
                end,
            ) {
                best = Some(end);
                break;
            }
            let slot = end - 1;
            candidate_state.remove(
                written_at[slot],
                &reads_at[slot],
                &temps_defined_at[slot],
                &temps_referenced_at[slot],
            );
            end -= 1;
        }
        let Some(end) = best else {
            return Err(PlanMappingError::mapping(format!(
                "elementwise body storage-buffer count {whole_count} exceeds the \
                 {limit_phrase} and the \
                 statement stream cannot be split within the budget"
            )));
        };
        split.push(indices[start..end].to_vec());
        start = end;
    }
    Ok(split)
}

/// Collect the temp links this splitter recognizes, as `(defined, referenced)` sets.
///
/// Call/runtime destinations and aggregate temp destinations are definitions; direct temp args,
/// plain operand forwards, and ordered aggregate operand fields are references. This is narrower
/// than full MIR use/def analysis: it does not recurse through computed values or projections. It
/// keeps recognized call/forward pairs together when local-only dependency analysis cannot.
fn statement_temp_sets(statement: &MirStatement) -> (BTreeSet<MirTempId>, BTreeSet<MirTempId>) {
    let mut defined = BTreeSet::new();
    let mut referenced = BTreeSet::new();
    match &statement.kind {
        MirStatementKind::RuntimeCall {
            destination, call, ..
        } => {
            if let Some(place) = destination
                && let MirPlaceBase::Temp(temp) = place.base.clone()
            {
                defined.insert(temp);
            }
            for arg in &call.args {
                if let Some(temp) = operand_temp(arg) {
                    referenced.insert(temp);
                }
            }
        }
        MirStatementKind::Assign { value, .. } => {
            if let Some(temp) = value_temp(value) {
                referenced.insert(temp);
            }
        }
        MirStatementKind::Call {
            destination, args, ..
        } => {
            if let Some(place) = destination
                && let MirPlaceBase::Temp(temp) = place.base.clone()
            {
                defined.insert(temp);
            }
            for arg in args {
                if let Some(temp) = operand_temp(arg) {
                    referenced.insert(temp);
                }
            }
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
            ..
        } => {
            if let MirPlaceBase::Temp(temp) = destination.base.clone() {
                defined.insert(temp);
            }
            let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                return (defined, referenced);
            };
            for item in items {
                if let MirAggregateItem::Operand(operand) = item
                    && let Some(temp) = operand_temp(operand)
                {
                    referenced.insert(temp);
                }
            }
        }
    }
    (defined, referenced)
}

/// Counted local/temp facts for a candidate statement range during descending cut search.
///
/// Counts preserve set membership when removing one statement with a repeated read or write.
/// `params` is the set of read locals not written in the range, not an alias or liveness proof.
/// The add walk grows ranges backward; removal shrinks the right end of a saved window.
#[derive(Clone, Default)]
struct SplitRangeState {
    read_counts: BTreeMap<MirLocalId, usize>,
    written_counts: BTreeMap<MirLocalId, usize>,
    params: BTreeSet<MirLocalId>,
    written: BTreeSet<MirLocalId>,
    defined_counts: BTreeMap<MirTempId, usize>,
    referenced_counts: BTreeMap<MirTempId, usize>,
    defined: BTreeSet<MirTempId>,
    referenced: BTreeSet<MirTempId>,
}

impl SplitRangeState {
    /// Add one statement to a backward-growing range; a range write suppresses that local's
    /// input.
    ///
    /// Read counts are retained even for written locals so removing the final writer can restore
    /// input membership. Temp definition/reference counts have independent membership sets.
    fn add(
        &mut self,
        written: Option<MirLocalId>,
        reads: &[MirLocalId],
        defined: &BTreeSet<MirTempId>,
        referenced: &BTreeSet<MirTempId>,
    ) {
        for &local in reads {
            *self.read_counts.entry(local).or_default() += 1;
            if !self.written.contains(&local) {
                self.params.insert(local);
            }
        }
        if let Some(local) = written {
            *self.written_counts.entry(local).or_default() += 1;
            self.written.insert(local);
            self.params.remove(&local);
        }
        for &temp in defined {
            *self.defined_counts.entry(temp).or_default() += 1;
            self.defined.insert(temp);
        }
        for &temp in referenced {
            *self.referenced_counts.entry(temp).or_default() += 1;
            self.referenced.insert(temp);
        }
    }

    /// Remove one statement from a candidate range and restore membership from remaining counts.
    fn remove(
        &mut self,
        written: Option<MirLocalId>,
        reads: &[MirLocalId],
        defined: &BTreeSet<MirTempId>,
        referenced: &BTreeSet<MirTempId>,
    ) {
        for &local in reads {
            decrement_count(&mut self.read_counts, &local);
        }
        if let Some(local) = written {
            decrement_count(&mut self.written_counts, &local);
            if !self.written_counts.contains_key(&local) {
                self.written.remove(&local);
            }
        }
        for &local in reads {
            self.refresh_param(local);
        }
        if let Some(local) = written {
            self.refresh_param(local);
        }
        for &temp in defined {
            decrement_count(&mut self.defined_counts, &temp);
            if !self.defined_counts.contains_key(&temp) {
                self.defined.remove(&temp);
            }
        }
        for &temp in referenced {
            decrement_count(&mut self.referenced_counts, &temp);
            if !self.referenced_counts.contains_key(&temp) {
                self.referenced.remove(&temp);
            }
        }
    }

    /// Treat a local as an input exactly when the range reads it but contains no write to it.
    fn refresh_param(&mut self, local: MirLocalId) {
        if self.read_counts.contains_key(&local) && !self.written.contains(&local) {
            self.params.insert(local);
        } else {
            self.params.remove(&local);
        }
    }
}

/// Remove zero-count entries so map membership can stand for presence in the current range.
fn decrement_count<K: Ord>(counts: &mut BTreeMap<K, usize>, key: &K) {
    if let Some(count) = counts.get_mut(key) {
        if *count > 1 {
            *count -= 1;
        } else {
            counts.remove(key);
        }
    }
}

/// Cache every range `[start, max_end)` by walking backward from a fixed candidate endpoint.
///
/// The caller supplies parallel per-statement tables of at least `max_end` entries. Saved states
/// let each cut search start from its largest candidate without rescanning all its statements.
fn split_window_states(
    max_end: usize,
    written_at: &[Option<MirLocalId>],
    reads_at: &[Vec<MirLocalId>],
    temps_defined_at: &[BTreeSet<MirTempId>],
    temps_referenced_at: &[BTreeSet<MirTempId>],
) -> Vec<SplitRangeState> {
    let mut states = vec![SplitRangeState::default(); max_end + 1];
    let mut state = SplitRangeState::default();
    for start in (0..max_end).rev() {
        state.add(
            written_at[start],
            &reads_at[start],
            &temps_defined_at[start],
            &temps_referenced_at[start],
        );
        states[start] = state.clone();
    }
    states
}

/// Return an operand's temp ID when directly represented as a temp or temp-based place.
///
/// Place projections are not inspected; constants, value IDs, and local-based places give `None`.
fn operand_temp(operand: &MirOperand) -> Option<MirTempId> {
    match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) => match place.base.clone() {
            MirPlaceBase::Temp(temp) => Some(temp),
            MirPlaceBase::Local(_) => None,
        },
        _ => None,
    }
}

/// Recognize only operand-forward values; computed values yield no temp link to the splitter.
fn value_temp(value: &radix_mir::MirValue) -> Option<MirTempId> {
    match &value.kind {
        radix_mir::MirValueKind::Operand(operand) => operand_temp(operand),
        _ => None,
    }
}

/// Find returned tuple fields for buffer-budget splitting, in tuple order.
///
/// Requires one block, a place/temp return, and a matching tuple `Construct` with ordered local
/// place operands. Matching uses destination base only; field projections are reduced to their
/// local bases. `None` means that this structural shape was not found, not a type error.
fn return_tuple_field_locals(function: &MirFunction) -> Option<Vec<MirLocalId>> {
    if function.blocks.len() != 1 {
        return None;
    }
    let block = &function.blocks[0];
    // The returned place base (local or temp) of the terminator.
    let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
        return None;
    };
    let base = match operand {
        MirOperand::Place(place) => place.base.clone(),
        MirOperand::Temp(temp) => MirPlaceBase::Temp(*temp),
        _ => return None,
    };
    let destination_matches = |place: &MirPlace| place.base == base;
    block.statements.iter().find_map(|statement| {
        let MirStatementKind::Construct {
            destination,
            aggregate,
        } = &statement.kind
        else {
            return None;
        };
        if !destination_matches(destination) {
            return None;
        }
        if aggregate.kind != MirAggregateKind::Tuple {
            return None;
        }
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return None;
        };
        items
            .iter()
            .map(|item| match item {
                MirAggregateItem::Operand(MirOperand::Place(place)) => {
                    radix_mir::read_analysis::place_local_base(place)
                }
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
    })
}

impl KernelDecomposition {
    /// Borrow the straight-line snapshot whose statement indices this plan stores.
    ///
    /// Returns the owned static-expansion snapshot when present; otherwise returns `source`
    /// unchanged without checking its identity. Supply the original source used for decomposition
    /// (or an unchanged clone), not a separately rewritten function with similar IDs. The borrow
    /// lasts no longer than either `self` or `source`.
    #[must_use]
    pub fn source_function<'a>(&'a self, source: &'a MirFunction) -> &'a MirFunction {
        self.expanded_source.as_deref().unwrap_or(source)
    }

    /// Reconstruct one synthetic function from this decomposition and the original source.
    ///
    /// Retains source function/block IDs, flags, and full local/temp declarations, while
    /// selecting statements and rebuilding input parameters. It is an emission view, not a fresh
    /// uniquely identified program function or a new `ValidatedMir` token. Use the same source
    /// snapshot as decomposition and a type table preserving its IDs.
    ///
    /// Multiple outputs return a freshly constructed tuple; a final tuple-field group also uses a
    /// tuple even for one exposed field. Otherwise the final group keeps the source terminator,
    /// an intermediate elementwise group returns its last local destination, and an intermediate
    /// recipe group returns nothing with the source return type. `output_param` retains the
    /// explicit output and trailing invocation-index parameters when an indexed-view ABI override
    /// is needed.
    ///
    /// # Panics
    ///
    /// Panics for an out-of-range subchain or source statement index, a source with no first
    /// block, or a missing synthetic output-tuple type in `types`. Call
    /// [`Self::intern_output_tuple_types`] on a compatible mutable table before reconstruction.
    /// IDs must resolve in that table. When adding tuple-return storage, reconstruction chooses
    /// `temps.len()` as the new temp ID (`u32::MAX` on conversion overflow); callers must ensure
    /// that ID is unused. This routine does not check freshness or validate the result.
    #[must_use]
    pub fn subchain_function(
        &self,
        source: &MirFunction,
        index: usize,
        types: &TypeTable,
    ) -> MirFunction {
        let source = self.source_function(source);
        let is_last = index + 1 == self.subchains.len();
        let plan_is_elementwise = matches!(
            self.subchains[index].plan,
            CollectionKernelPlan::Elementwise
        );
        build_subchain_function(
            source,
            &self.subchains[index].statements,
            &self.subchains[index].outputs,
            is_last,
            plan_is_elementwise,
            self.subchains[index].output_param,
            &self.subchains[index].extra_output_params,
            types,
        )
    }

    /// Intern every tuple type needed by [`Self::subchain_function`] into a compatible type
    /// table.
    ///
    /// Includes multi-output intermediate groups and final tuple-field groups, including
    /// one-field tuples. Hash-consing makes repeated calls idempotent. Existing semantic IDs must
    /// still resolve as in `source`; callers commonly extend a snapshot of the source type table.
    /// This changes only the supplied table, not the source, statements, or decomposition.
    /// Missing local types use the same source-return-type fallback as reconstruction.
    pub fn intern_output_tuple_types(&self, source: &MirFunction, types: &mut TypeTable) {
        let source = self.source_function(source);
        for (position, subchain) in self.subchains.iter().enumerate() {
            let is_last = position + 1 == self.subchains.len();
            if !needs_synthetic_tuple_return(&subchain.outputs, is_last, source) {
                continue;
            }
            let element_ids: Vec<TypeId> = subchain
                .outputs
                .iter()
                .map(|&local| source_local_ty(source, local).semantic_id())
                .collect();
            types.tuple(element_ids);
        }
    }

    /// Return the source tuple's field-local bindings in full result-tuple order.
    ///
    /// The scan uses the owned expansion snapshot when present, otherwise the supplied `source`.
    /// It recognizes a single-block place/temp return and an ordered tuple `Construct` of local
    /// places with the same destination base; projections are not rejected, and fields are
    /// reduced to local bases. `None` means an unrecognized return shape; a recognized empty
    /// construction yields an empty vector. The first matching construction with recognized
    /// fields wins, without a reaching-definition check.
    ///
    /// These full-tuple positions differ from a subchain's local output positions. Consumers map
    /// a field local through [`Self::producer_position`] to find an exposed output slot.
    #[must_use]
    pub fn return_tuple_fields(&self, source: &MirFunction) -> Option<Vec<MirLocalId>> {
        source_return_tuple_fields(self.source_function(source))
    }

    /// Find the first exposed output for `local` as `(subchain index, output index)`.
    ///
    /// Output positions follow each group's `outputs` ordering, the ordering used by flattened
    /// ABI output slots. `None` means the local is not exposed by any group; it need not mean the
    /// local was never written. With repeated output writers the first match wins, not the last
    /// definition.
    #[must_use]
    pub fn producer_position(&self, local: MirLocalId) -> Option<(usize, usize)> {
        self.subchains
            .iter()
            .enumerate()
            .find_map(|(index, subchain)| {
                subchain
                    .outputs
                    .iter()
                    .position(|&output| output == local)
                    .map(|position| (index, position))
            })
    }
}

/// Find the source return's ordered tuple-field local bases, or `None` for other shapes.
///
/// Requires one block and matches tuple construction to a place/temp return by base ID, without
/// checking projections. Both local and temp return assemblies must resolve so final subchains
/// can expose field buffers instead of a nested tuple resource.
fn source_return_tuple_fields(source: &MirFunction) -> Option<Vec<MirLocalId>> {
    if source.blocks.len() != 1 {
        return None;
    }
    let block = &source.blocks[0];
    let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
        return None;
    };
    // The returned place base: the local-return assembly resolves through the
    // local; a TEMP-return assembly (the `return tuple<..> [...]` lowering
    // constructs into a result temp) resolves through the same construct.
    // Both shapes must resolve — a temp-shaped assembly the field scan cannot
    // see leaves a tuple-return last subchain without its field output set,
    // and the kept live source assembly is then an aggregate the emitters
    // refuse (the same two shapes the ABI's result-tuple scan and the
    // constructor's `tuple_return_locals` resolve).
    let returned = match operand {
        MirOperand::Place(place) => place.base.clone(),
        MirOperand::Temp(temp) => MirPlaceBase::Temp(*temp),
        _ => return None,
    };
    block.statements.iter().find_map(|statement| {
        let MirStatementKind::Construct {
            destination,
            aggregate,
        } = &statement.kind
        else {
            return None;
        };
        if destination.base != returned {
            return None;
        }
        if aggregate.kind != MirAggregateKind::Tuple {
            return None;
        }
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return None;
        };
        items
            .iter()
            .map(|item| match item {
                MirAggregateItem::Operand(MirOperand::Place(place)) => {
                    radix_mir::read_analysis::place_local_base(place)
                }
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
    })
}

/// Whether reconstruction must return an output-set tuple for ABI flattening.
///
/// Every multi-output group qualifies. A final group exposing fields of a recognized source tuple
/// also qualifies with one output; an empty output set never triggers that special case.
fn needs_synthetic_tuple_return(
    outputs: &[MirLocalId],
    is_last: bool,
    source: &MirFunction,
) -> bool {
    if outputs.len() > 1 {
        return true;
    }
    is_last && !outputs.is_empty() && source_return_tuple_fields(source).is_some()
}

/// Clone a source group into the emission-shaped synthetic used by shared planning.
///
/// Keeps the source IDs and full declaration tables so existing operands and layout lookups keep
/// their meaning. Inputs come from the statement read/write scan; an explicit-output override
/// adds the source output and trailing unread parameters. The synthetic's return posture depends
/// on output count, final-group status, and elementwise classification, not just the source
/// return.
///
/// # Panics
///
/// Panics for missing block/statement indices or a synthetic tuple type not already in `types`.
/// The new tuple temp uses the declaration count as its ID, saturating to `u32::MAX`; uniqueness
/// therefore relies on the source's temp-ID allocation convention.
fn build_subchain_function(
    source: &MirFunction,
    indices: &[usize],
    outputs: &[MirLocalId],
    is_last: bool,
    plan_is_elementwise: bool,
    output_param: Option<MirLocalId>,
    extra_output_params: &[MirLocalId],
    types: &TypeTable,
) -> MirFunction {
    let block = &source.blocks[0];
    let span = source.span;
    let params = match output_param {
        Some(output) => {
            explicit_output_subchain_params(source, indices, output, extra_output_params)
        }
        None => subchain_params(source, indices),
    };

    let mut statements: Vec<MirStatement> = indices
        .iter()
        .map(|&index| block.statements[index].clone())
        .collect();

    // Tuple returns expose each consumed output as a distinct ABI resource. Preserve output
    // order and source local types; interning here is impossible through the borrowed table.
    // A final scalar group retains the source terminator, while an intermediate elementwise
    // join needs an explicit return so the expression planner sees its cross-kernel product.
    let mut temps = source.temps.clone();
    let (terminator, return_ty) = if needs_synthetic_tuple_return(outputs, is_last, source) {
        let element_ids: Vec<TypeId> = outputs
            .iter()
            .map(|&local| source_local_ty(source, local).semantic_id())
            .collect();
        let tuple_id = types.find_tuple(&element_ids).unwrap_or_else(|| {
            panic!(
                "subchain output set {outputs:?} has no interned tuple return type for \
                 elements {element_ids:?}; the caller must intern \
                 `Type::Tuple(elements)` before building the subchain synthetic"
            )
        });
        let tuple_ty = MirType::semantic(tuple_id);
        let tuple_temp = MirTempId(u32::try_from(temps.len()).unwrap_or(u32::MAX));
        temps.push(MirTemp {
            id: tuple_temp,
            ty: tuple_ty,
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(tuple_temp),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty: tuple_ty,
                    fields: MirAggregateFields::Ordered(
                        outputs
                            .iter()
                            .map(|&local| {
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(local)))
                            })
                            .collect(),
                    ),
                },
            },
            span,
        });
        (
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(tuple_temp))),
                span,
            },
            tuple_ty,
        )
    } else if output_param.is_some()
        && (!is_last
            || radix_mir::read_analysis::terminator_return_local(&block.terminator.kind)
                .is_some_and(|local| {
                    !indices.iter().any(|&index| {
                        radix_mir::read_analysis::statement_destination(&block.statements[index])
                            == Some(local)
                    })
                }))
    {
        // This stage publishes only its mutable output, not another stage's return value.
        let void = types.primitive(radix_types::Primitive::Void);
        (
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            MirType::semantic(void),
        )
    } else if is_last {
        // The last subchain keeps the source return terminator: the return
        // local keeps its original id, so the scalar-return reduction shape
        // survives the slice.
        (block.terminator.clone(), source.return_ty)
    } else if plan_is_elementwise && output_param.is_none() {
        // An explicit output-parameter subchain also stays void: its param
        // write is live through the param-write liveness rule, and a void
        // return keeps the whole-ABI synthesis on the single-output form that
        // binds the MutRef parameter as the indexed-view output. A returned
        // stage local here would synthesize the return-buffer ABI, whose
        // output carries no source-local identity for the constructor to join.
        // A sunk constant can appear after the actual live result in statement order. Prefer
        // the output selected by cross-group liveness over that trailing destination.
        if let [local] = outputs {
            (
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        *local,
                    )))),
                    span,
                },
                source_local_ty(source, *local),
            )
        } else {
            elementwise_subchain_return(source, block, indices)
        }
    } else {
        (
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            source.return_ty,
        )
    };

    MirFunction {
        id: source.id,
        source: source.source,
        name: source.name,
        params,
        locals: source.locals.clone(),
        temps,
        blocks: vec![MirBlock {
            id: block.id,
            statements,
            terminator,
            span: block.span,
        }],
        return_ty,
        error_ty: source.error_ty,
        is_async: source.is_async,
        is_generator: source.is_generator,
        is_arena: source.is_arena,
        shader_stage: source.shader_stage,
        span,
    }
}

/// Build owned input parameters in first-read order from the selected statements.
///
/// Records each statement's destination before scanning its reads, and suppresses inputs already
/// written in the group. Names are cleared and modes become `Owned`. This is not general mutable
/// read/write analysis: the device candidate must have a compatible straight-line shape. Missing
/// local types use `source_local_ty`'s return-type fallback.
fn subchain_params(source: &MirFunction, indices: &[usize]) -> Vec<MirParam> {
    let block = &source.blocks[0];
    let mut written: BTreeSet<MirLocalId> = BTreeSet::new();
    let mut read_order: Vec<MirLocalId> = Vec::new();
    for &index in indices {
        let statement = &block.statements[index];
        if let Some(destination) = radix_mir::read_analysis::statement_destination(statement) {
            written.insert(destination);
        }
        for local in radix_mir::read_analysis::statement_read_locals(statement) {
            if !written.contains(&local) && !read_order.contains(&local) {
                read_order.push(local);
            }
        }
    }
    let span = source.span;
    read_order
        .into_iter()
        .map(|local| MirParam {
            local,
            name: None,
            ty: source_local_ty(source, local),
            mode: MirParamMode::Owned,
            span,
        })
        .collect()
}

/// Copy eligible constant definitions into every group that reads them, removing unused holders.
///
/// Without sinking, a broadcast constant read by a later group becomes a cross-kernel tensor
/// output. Its full extent can exceed the producer recipe's dispatch, leaving part unwritten.
/// Recomputing a pure constant at each reader avoids that artificial buffer dependency.
///
/// Candidates are unprojected constant assignments to non-parameter locals written exactly once,
/// excluding the direct return local recognized by shared read analysis. Tuple fields are not
/// separately excluded by that direct-return test. A definition moves only if some other group
/// reads it; inserted indices are sorted back into source order and empty groups are removed.
fn sink_constant_statements(
    function: &MirFunction,
    block: &MirBlock,
    mut slices: Vec<Vec<usize>>,
) -> Vec<Vec<usize>> {
    let statements = &block.statements;
    let mut writes: BTreeMap<MirLocalId, usize> = BTreeMap::new();
    for statement in statements {
        if let Some(local) = radix_mir::read_analysis::statement_destination(statement) {
            *writes.entry(local).or_default() += 1;
        }
    }
    let returned = radix_mir::read_analysis::terminator_return_local(&block.terminator.kind);
    let constants: Vec<(usize, MirLocalId)> = statements
        .iter()
        .enumerate()
        .filter_map(|(index, statement)| {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                return None;
            };
            let MirValueKind::Operand(MirOperand::Constant(_)) = &value.kind else {
                return None;
            };
            let local = radix_mir::read_analysis::place_local_base(place)
                .filter(|_| place.projections.is_empty())?;
            let is_param = function.params.iter().any(|param| param.local == local);
            (writes.get(&local) == Some(&1) && !is_param && returned != Some(local))
                .then_some((index, local))
        })
        .collect();
    for (index, local) in constants {
        let readers: Vec<usize> = slices
            .iter()
            .enumerate()
            .filter(|(_, slice)| {
                slice.iter().any(|&other| {
                    other != index
                        && radix_mir::read_analysis::statement_reads_local(
                            &statements[other],
                            local,
                        )
                })
            })
            .map(|(position, _)| position)
            .collect();
        let holder = slices.iter().position(|slice| slice.contains(&index));
        if readers.is_empty() || (readers.len() == 1 && holder == Some(readers[0])) {
            continue;
        }
        for (position, slice) in slices.iter_mut().enumerate() {
            let reads = readers.contains(&position);
            let holds = slice.contains(&index);
            if reads && !holds {
                slice.push(index);
                slice.sort_unstable();
            } else if holds && !reads {
                slice.retain(|&other| other != index);
            }
        }
    }
    slices.retain(|slice| !slice.is_empty());
    slices
}

/// Merge an output-parameter store slice into the consecutive one before it when both write
/// whole tensors of one domain and the later slice reads nothing the earlier one wrote.
///
/// The slicer closes a group after every output-parameter store, so two independent stores land
/// in consecutive single-output slices. Fusing them gives one subchain whose synthetic function
/// carries both `mut` parameters; the ABI binds the second as an extra output, so one dispatch
/// writes both, and a following scalar entry return keeps its own subchain. A differing or
/// runtime-shaped domain, a recipe op in either slice, a read of a value the earlier slice
/// wrote, or a merged last slice that also writes the entry-return local keeps the slices apart.
/// Output identities and the read barrier were already checked by `explicit_output_params`.
fn fuse_adjacent_output_stores(
    function: &MirFunction,
    block: &MirBlock,
    slices: Vec<Vec<usize>>,
    output_params: Vec<Option<MirLocalId>>,
    validation: &MirValidationContext<'_>,
) -> (
    Vec<Vec<usize>>,
    Vec<Option<MirLocalId>>,
    Vec<Vec<MirLocalId>>,
) {
    use radix_mir::read_analysis::{statement_destination, statement_reads_local};

    let return_local = radix_mir::read_analysis::terminator_return_local(&block.terminator.kind);
    let param_of = |local: MirLocalId| function.params.iter().find(|param| param.local == local);
    let has_recipe = |indices: &[usize]| {
        indices.iter().any(|&index| {
            radix_mir::collection_ops::statement_collection_op(&block.statements[index])
                .is_some_and(is_recipe_op)
        })
    };
    let fuses_with = |prior: &[usize],
                      prior_output: MirLocalId,
                      output: MirLocalId,
                      indices: &[usize],
                      is_last: bool| {
        let same_domain =
            param_of(prior_output)
                .zip(param_of(output))
                .is_some_and(|(first, second)| {
                    radix_mir::abi::same_output_domain(first, second, validation)
                });
        let prior_writes: Vec<MirLocalId> = prior
            .iter()
            .filter_map(|&index| statement_destination(&block.statements[index]))
            .collect();
        let reads_prior = indices.iter().any(|&index| {
            prior_writes
                .iter()
                .any(|&written| statement_reads_local(&block.statements[index], written))
        });
        let writes_return = is_last
            && return_local.is_some_and(|local| {
                prior
                    .iter()
                    .chain(indices)
                    .any(|&index| statement_destination(&block.statements[index]) == Some(local))
            });
        same_domain && !has_recipe(prior) && !has_recipe(indices) && !reads_prior && !writes_return
    };
    // Each entry is one group: its statements, its primary output and its fused extra outputs.
    let mut groups: Vec<(Vec<usize>, Option<MirLocalId>, Vec<MirLocalId>)> = Vec::new();
    for (position, indices) in slices.into_iter().enumerate() {
        let Some(output) = output_params[position] else {
            groups.push((indices, None, Vec::new()));
            continue;
        };
        let is_last = position + 1 == output_params.len();
        // Take the prior group out, so a merge and a push both leave one entry per group.
        let prior = groups.pop();
        match prior {
            Some((mut prior_indices, Some(prior_output), mut prior_extras))
                if fuses_with(&prior_indices, prior_output, output, &indices, is_last) =>
            {
                prior_indices.extend(indices);
                prior_extras.push(output);
                groups.push((prior_indices, Some(prior_output), prior_extras));
            }
            other => {
                groups.extend(other);
                groups.push((indices, Some(output), Vec::new()));
            }
        }
    }
    let mut fused = Vec::with_capacity(groups.len());
    let mut outputs = Vec::with_capacity(groups.len());
    let mut extras = Vec::with_capacity(groups.len());
    for (indices, output, extra) in groups {
        fused.push(indices);
        outputs.push(output);
        extras.push(extra);
    }
    (fused, outputs, extras)
}

/// The explicit output parameter each group stores into, by group position.
///
/// Any group may store one `mut` output parameter: its kernel is the indexed-view kernel whose
/// output is that parameter. Slicing closes the open group immediately after each non-returned
/// output-parameter store, so independent per-parameter stores land in their own groups and
/// decompose as one indexed-view kernel per parameter. Fails closed when a group still stores
/// two output parameters, when two groups store the same one, or when a statement reads a
/// stored output parameter (a subchain output parameter is write-only).
fn explicit_output_params(
    function: &MirFunction,
    block: &MirBlock,
    slices: &[Vec<usize>],
) -> Result<Vec<Option<MirLocalId>>, PlanMappingError> {
    let mut per_slice = vec![None; slices.len()];
    let outputs: BTreeSet<MirLocalId> = function
        .params
        .iter()
        .filter(|param| param.mode == MirParamMode::MutRef)
        .map(|param| param.local)
        .collect();
    if outputs.is_empty() {
        return Ok(per_slice);
    }
    let mut stored_by: BTreeMap<MirLocalId, usize> = BTreeMap::new();
    for (position, indices) in slices.iter().enumerate() {
        for &index in indices {
            let Some(destination) =
                radix_mir::read_analysis::statement_destination(&block.statements[index])
                    .filter(|local| outputs.contains(local))
            else {
                continue;
            };
            let slot: &mut Option<MirLocalId> = &mut per_slice[position];
            if slot.is_some_and(|earlier| earlier != destination) {
                return Err(PlanMappingError::mapping(format!(
                    "device function body stores to more than one output parameter in subchain \
                     {position} of {} and cannot decompose (a subchain kernel has one output \
                     parameter)",
                    slices.len()
                )));
            }
            *slot = Some(destination);
            if let Some(&earlier) = stored_by.get(&destination)
                && earlier != position
            {
                return Err(PlanMappingError::mapping(format!(
                    "device function body stores to its output parameter local {} in subchains \
                     {earlier} and {position} and cannot decompose (each output parameter has \
                     one producing subchain)",
                    destination.0
                )));
            }
            stored_by.insert(destination, position);
        }
    }
    for &output in stored_by.keys() {
        let reads_output = slices.iter().flatten().any(|&index| {
            radix_mir::read_analysis::statement_reads_local(&block.statements[index], output)
        });
        if reads_output {
            return Err(PlanMappingError::mapping(format!(
                "device function body reads its output parameter local {} and cannot decompose \
                 into subchain kernels (a subchain output parameter is write-only)",
                output.0
            )));
        }
    }
    Ok(per_slice)
}

/// Append the explicit output and trailing unread source parameters to a group's inputs.
///
/// Ordinary external inputs come from `subchain_params` with cleared names and `Owned` modes. The
/// output parameter and the final contiguous run of parameters not read by source statements are
/// cloned with their source names/modes, retaining the indexed-view invocation-index shape. If
/// `output` is not a source parameter, return the ordinary inputs without that local.
/// The further `extra_outputs` of a fused slice follow it with their own `MutRef` modes, so
/// the ABI binds each as an extra output of the same dispatch.
fn explicit_output_subchain_params(
    source: &MirFunction,
    indices: &[usize],
    output: MirLocalId,
    extra_outputs: &[MirLocalId],
) -> Vec<MirParam> {
    let mut params: Vec<MirParam> = subchain_params(source, indices)
        .into_iter()
        .filter(|param| param.local != output && !extra_outputs.contains(&param.local))
        .collect();
    let Some(output_position) = source.params.iter().position(|param| param.local == output) else {
        return params;
    };
    params.push(source.params[output_position].clone());
    for &extra in extra_outputs {
        if let Some(param) = source.params.iter().find(|param| param.local == extra) {
            params.push(param.clone());
        }
    }
    let read_anywhere: BTreeSet<MirLocalId> = source
        .blocks
        .iter()
        .flat_map(|block| {
            block
                .statements
                .iter()
                .flat_map(radix_mir::read_analysis::statement_read_locals)
        })
        .collect();
    let trailing_unread = source.params[output_position + 1..]
        .iter()
        .rev()
        .take_while(|param| !read_anywhere.contains(&param.local))
        .count();
    let trailing_start = source.params.len() - trailing_unread;
    params.extend(
        source.params[trailing_start..]
            .iter()
            // The tail run may cross another subchain's stored output parameter: that local
            // is neither read nor stored by this subchain, and carrying its `MutRef` mode
            // would make the ABI see a second output (or an index of a tensor). Only
            // value/index tail parameters ride along.
            .filter(|param| param.mode != MirParamMode::MutRef)
            .cloned(),
    );
    params
}

/// Expose an intermediate elementwise group's last local write to planner liveness and ABI.
///
/// If no local destination exists, keep the source return type but return nothing. The returned
/// local need not be a recipe result, since joins can consist entirely of elementwise math.
fn elementwise_subchain_return(
    source: &MirFunction,
    block: &MirBlock,
    indices: &[usize],
) -> (MirTerminator, MirType) {
    let span = source.span;
    // The join's product is consumed outside this synthetic; an explicit return prevents the
    // elementwise planner from treating that last write as dead inside the isolated group.
    let last_local = indices.iter().rev().find_map(|&index| {
        radix_mir::read_analysis::statement_destination(&block.statements[index])
    });
    if let Some(local) = last_local {
        (
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(local)))),
                span,
            },
            source_local_ty(source, local),
        )
    } else {
        (
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            source.return_ty,
        )
    }
}

/// Resolve a source parameter/local type for synthetic inputs and outputs.
///
/// Uses the shared local lookup, falling back to `source.return_ty` when the ID is undeclared.
/// Temp IDs are a separate namespace and are never synthetic parameters through this helper.
fn source_local_ty(source: &MirFunction, local: MirLocalId) -> MirType {
    radix_mir::local_ty::local_ty(source, local).unwrap_or(source.return_ty)
}

/// Whether a recipe's local destination is absent from all source reads.
///
/// Parameter destinations are always live to preserve side-effect writes. No local destination
/// also means not dead, so a temp-producing recipe is retained. Reads include statements and
/// terminators across the entire source, not merely the candidate group; this is not transitive
/// dead-code elimination.
fn statement_destination_is_dead(function: &MirFunction, statement: &MirStatement) -> bool {
    let Some(destination) = radix_mir::read_analysis::statement_destination(statement) else {
        return false;
    };
    if function
        .params
        .iter()
        .any(|param| param.local == destination)
    {
        return false;
    }
    for block in &function.blocks {
        for other in &block.statements {
            if radix_mir::read_analysis::statement_reads_local(other, destination) {
                return false;
            }
        }
        if radix_mir::read_analysis::terminator_reads_local(&block.terminator.kind, destination) {
            return false;
        }
    }
    true
}
#[cfg(test)]
#[path = "kernel_decomposition_test.rs"]
mod tests;

#[cfg(test)]
#[path = "pointwise_fusion_test.rs"]
mod pointwise_fusion_test;
