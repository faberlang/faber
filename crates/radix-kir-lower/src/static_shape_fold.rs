//! Lower static tensor-shape construction before device signature and kernel planning.
//!
//! This pass borrows one lowered `MirFunction` and its coherent `MirValidationContext`, then
//! returns an owned rewritten body plus local-keyed shape facts. It first folds recognized
//! expansion witnesses (`tensor_expansion`), then resolves shift views (`kernel_shift_view`),
//! before replacing `TensorShape` with constant dimensions and `TensorCreate` with `TensorFill`.
//! `TensorFromFlat` retains its data movement and only gains a fact. General operation admission
//! belongs to `device_program_plans`, not to this rewrite.
//!
//! Tensor queries require direct `Type::Tensor` types with dimensions resolvable to `i64`;
//! aliases are not unwrapped here. Receivers must be local-based operands whose base type is
//! the tensor type. Temp results may be identified through lowered `Local <- Temp` copies.
//! That map is whole-function and last-copy-wins: callers must provide unambiguous copies and
//! stable shape-source locals, not rely on a dominance or mutation proof from this pass.
//!
//! Shape sources are collected before rewriting so creates can reuse a matching source tensor
//! as a shape-only fill receiver; otherwise the original seed remains the receiver. A final,
//! single read-set pass removes unread local-destination array/tensor constructs. Narrow follow-up
//! filters remove dead folded shape-query forwards and literal create shape temps. This is not
//! general dead-code elimination and leaves declarations in place.
//!
//! Missing static facts and unsupported recognized forms return `ShapeFoldError`, never an
//! implicit host execution path. Raw folding does not validate the result or prove device
//! support; `admit_device_shape_materialization` additionally derives a signature and plan,
//! while `fold_validated_device_program` revalidates changed programs. Inputs are not mutated;
//! helper type-equality queries may populate arena memoization. No files, tools, launches, or
//! emitted diagnostics are involved. Device-program construction consumes the rewritten bodies;
//! this module reports facts but does not attach buffer versions or allocate device storage.

use crate::device_program_plans::kernel_plan_for_function;
use crate::kernel_plan::CollectionKernelPlan;
use radix_mir::abi::MirKernelSignature;
use radix_mir::figura::i64s_from_literal_index;
pub use radix_mir::shape_fold_error::{ShapeFoldError, ShapeFoldKind};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp,
    MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId, MirType,
    MirValidationContext, MirValueKind, ValidatedMir,
};
use radix_types::Type;
use std::collections::{BTreeMap, BTreeSet};

/// Originating operation for a reported local shape, not the final rewritten statement kind.
/// Expansion-witness and shift-view rewrites do not add variants or facts here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeFactSource {
    /// `magnitudines()` on a static tensor folded to its literal dims.
    Magnitudines,
    /// `crea(lr, shape)` folded to a scalar-broadcast fill.
    Crea,
    /// `TensorFromFlat` whose direct result type has concrete dimensions; the call is retained.
    FromFlat,
}

/// Concrete tensor-shape metadata associated with one local in the input function.
///
/// `Magnitudines` facts name a dimension-list local but describe its source tensor; `Crea` and
/// `FromFlat` facts describe their tensor destination. Facts are collected before dead-artifact
/// filtering and may therefore name a local whose defining construct is later removed. Public
/// construction does not enforce dimension/type/count agreement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedShapeFact {
    /// Function-local identity, possibly traced from a temp result through a bare copy.
    /// This is not a program-wide buffer identity or an array position in the local table.
    pub local: MirLocalId,
    /// Concrete extents in axis order; rank is `dims.len()`. Empty means rank zero, not an
    /// unknown shape, and zero extents are allowed by this module.
    pub dims: Vec<i64>,
    /// Semantic tensor-cell type in the supplied validation arena, without a layout hint.
    /// For `Magnitudines`, this is not the element type of the constructed dimension list.
    pub element_ty: MirType,
    /// Product of extents, saturating at `u64::MAX` on overflow. An empty shape counts as one;
    /// a zero extent makes the count zero. This is not an exact allocation-size proof.
    pub element_count: u64,
    /// Which shape construction folded.
    pub source: ShapeFactSource,
}

/// Shape facts recorded while rewriting one function, without a function-ID wrapper.
/// Keep the report paired with its function and validation arena; it is not a global side table.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShapeFoldReport {
    /// Facts in stored block/statement order, not CFG execution order. May contain repeated
    /// locals; empty means no reportable shape construction, not that the body is device-ready.
    pub facts: Vec<FoldedShapeFact>,
}

/// Owned output of raw shape rewriting; not a validation or device-admission token.
/// The input function and context remain available to the caller on either success or error.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeFoldOutcome {
    /// Rewritten clone with original identity and surviving statement spans. Unread artifact
    /// constructs may be removed; unsupported non-shape operations can still remain.
    pub function: MirFunction,
    /// Local-keyed facts recorded before artifact filtering; no buffer metadata is changed.
    pub report: ShapeFoldReport,
}

/// Folded function with a successfully derived storage-buffer signature and shared kernel plan.
/// This describes planner admission, not target compilation, execution, or device allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeFoldedAdmission {
    /// The folded function (the body the constructor plans).
    pub function: MirFunction,
    /// Shared plan for this exact rewritten body. A successful planner result with no recipe
    /// is represented explicitly as `CollectionKernelPlan::Elementwise`.
    pub plan: CollectionKernelPlan,
    /// Facts for the caller to carry into materialization; admission does not attach them to
    /// any buffer or allocate a version.
    pub facts: Vec<FoldedShapeFact>,
}

/// Dimensions of a traced `TensorShape` result, keyed externally by its result local.
/// `source_receiver` is `None` when no local-based receiver can be named; dimensions alone do
/// not supply an operand suitable for replacing a create's seed receiver.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShapeSource {
    dims: Vec<i64>,
    source_receiver: Option<MirLocalId>,
}

/// Rewrite concrete shape construction in a lowered function without mutating the input.
///
/// `validation` must own all type/index IDs. The caller supplies well-formed runtime calls and
/// lowered temp-to-local copies with unambiguous identities: copies and shape-source locals are
/// gathered globally without ordering or reassignment checks. `TensorShape` receivers need a
/// resolvable local tensor type; create/from-flat results need a direct concrete tensor type and
/// a local destination or a temp copied to a local. Projections are not validated here.
///
/// Expansion witnesses and shift views are resolved first. Stored shape results become constant
/// arrays; destination-free shape calls remain after receiver checking. Creates become fills,
/// using a matching traced shape-source tensor when available and the original receiver otherwise.
/// From-flat calls remain unchanged. Unread local array/tensor
/// constructs are filtered once using the rewritten body's read set; temps and forwarding
/// assignments are not removed by that final filter. The result still needs validation and
/// device planning. Facts retain stored order and may describe removed constructs.
///
/// # Errors
/// Returns the first [`ShapeFoldError`] from witness/view resolution or a selected shape
/// operation: missing receiver/type/dimensions, an untraceable create/from-flat destination,
/// missing fill scalar, or a non-tensor result. No partial body is returned and no host fallback
/// is chosen; unrelated unsupported operations can survive for later admission to refuse.
///
/// # Panics
/// Out-of-arena type/index IDs may panic in type queries. Index graphs must be acyclic, and
/// shift-view rewriting requires room for fresh `u32` temp/value IDs; its unchecked ID increments
/// may overflow when checks are enabled. This pass does not validate arbitrarily constructed MIR.
pub fn fold_static_shapes(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<ShapeFoldOutcome, ShapeFoldError> {
    let expansion_folded =
        radix_mir::tensor_expansion::fold_expansion_witnesses(function, validation)?;
    let views_resolved =
        radix_mir::kernel_shift_view::resolve_kernel_shift_views(&expansion_folded, validation)?;
    let function = views_resolved.as_ref().unwrap_or(&expansion_folded);
    // Lowering commonly writes call results into a temp followed by a local copy. Facts need
    // the source-level local, while rewritten calls must keep their original temp destination.
    // This global map assumes unambiguous copies; insertion keeps the last target encountered
    // and deliberately does not establish adjacency, dominance, or single assignment.
    let mut temp_to_local: BTreeMap<MirTempId, MirLocalId> = BTreeMap::new();
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                continue;
            };
            let MirPlaceBase::Local(local) = place.base else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let MirValueKind::Operand(MirOperand::Temp(temp)) = &value.kind else {
                continue;
            };
            temp_to_local.insert(*temp, local);
        }
    }

    // Collect source dimensions before rewriting: replacing a shape call with an array would
    // otherwise lose the receiver that can replace a create's shape-only seed operand.
    let shape_sources = resolve_shape_sources(function, validation, &temp_to_local)?;

    // Build owned blocks so any refusal discards the candidate rather than exposing a
    // partially rewritten function or a report for a failed fold.
    let mut facts: Vec<FoldedShapeFact> = Vec::new();
    let mut blocks = Vec::with_capacity(function.blocks.len());
    for block in &function.blocks {
        let mut folded_block = block.clone();
        folded_block.statements = block
            .statements
            .iter()
            .map(|statement| {
                fold_statement(
                    statement,
                    &shape_sources,
                    &temp_to_local,
                    function,
                    validation,
                    &mut facts,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        blocks.push(folded_block);
    }

    // Compute reads after rewriting: creates no longer consume dimension lists and fills do
    // not consume the seed's value. Escaping shape lists must remain for later admission to
    // reject rather than being silently erased. This is one snapshot, not fixed-point DCE.
    let mut folded = function.clone();
    folded.blocks = blocks;
    let read_set = radix_mir::read_analysis::function_read_locals(&folded);
    for block in &mut folded.blocks {
        block.statements.retain(|statement| {
            if !is_fold_artifact(statement) {
                return true;
            }
            match radix_mir::read_analysis::statement_destination(statement) {
                // A fold artifact stays only while its value is still read
                // (a shape list consumed outside the folded creates, or a
                // vacua template still referenced by an unfolded create).
                None => true,
                Some(local) => read_set.contains(&local),
            }
        });
    }

    erase_dead_forwarded_shapes(function, &mut folded);
    erase_dead_literal_shape_temps(function, &mut folded);

    Ok(ShapeFoldOutcome {
        function: folded,
        report: ShapeFoldReport { facts },
    })
}

/// Remove only folded `TensorShape` temps and their dead forwarding copies. This is
/// deliberately narrower than dead-chain elimination: arbitrary array producers and
/// calls remain intact. Complex read forms are left for a later, complete liveness pass.
fn erase_dead_forwarded_shapes(original: &MirFunction, folded: &mut MirFunction) {
    use radix_mir::read_analysis::{
        function_read_locals, statement_destination_place, temp_directly_read, temp_forward_local,
    };
    if folded.blocks.len() != 1
        || !matches!(
            folded.blocks[0].terminator.kind,
            radix_mir::MirTerminatorKind::Return(_)
                | radix_mir::MirTerminatorKind::ReturnError(_)
                | radix_mir::MirTerminatorKind::ReturnThread
                | radix_mir::MirTerminatorKind::Unreachable
        )
        || folded.blocks[0]
            .statements
            .iter()
            .any(|statement| match &statement.kind {
                MirStatementKind::Call { .. } => true,
                MirStatementKind::Assign { value, .. } => {
                    matches!(value.kind, MirValueKind::Option(_))
                }
                MirStatementKind::RuntimeCall { call, .. } => {
                    !matches!(call.intrinsic, MirIntrinsic::Collection(_))
                }
                _ => false,
            })
    {
        return;
    }
    let read_locals = function_read_locals(folded);
    // Value operands can refer to the forwarding assignment independently of its local.
    #[derive(Default)]
    struct ValueReads(std::collections::BTreeSet<radix_mir::MirValueId>);
    impl radix_mir::visit::MirVisitor for ValueReads {
        fn visit_operand(&mut self, operand: &MirOperand) {
            if let MirOperand::Value(id) = operand {
                self.0.insert(*id);
            }
            radix_mir::visit::walk_operand(self, operand);
        }
    }
    let mut value_reads = ValueReads::default();
    radix_mir::visit::MirVisitor::visit_function(&mut value_reads, folded);
    let candidates: Vec<_> = original.blocks.iter().flat_map(|block| &block.statements).filter_map(|statement| {
        let MirStatementKind::RuntimeCall { destination: Some(place), call } = &statement.kind else { return None };
        if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorShape) || !place.projections.is_empty() { return None; }
        let MirPlaceBase::Temp(temp) = place.base else { return None };
        let is_static_array = folded.blocks[0].statements.iter().any(|statement| matches!(&statement.kind,
            MirStatementKind::Construct { destination, aggregate } if destination.base == MirPlaceBase::Temp(temp)
                && destination.projections.is_empty() && aggregate.kind == MirAggregateKind::Array
                && matches!(&aggregate.fields, MirAggregateFields::Ordered(items) if items.iter().all(|item|
                    matches!(item, MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(_))))))));
        if !is_static_array { return None; }
        let local = temp_forward_local(folded, temp)?;
        if folded.blocks[0].statements.iter().any(|statement| matches!(&statement.kind,
            MirStatementKind::Assign { place, value } if place.base == MirPlaceBase::Local(local)
                && place.projections.is_empty() && matches!(value.kind, MirValueKind::Operand(MirOperand::Temp(t)) if t == temp)
                && value_reads.0.contains(&value.id))) { return None; }
        if read_locals.contains(&local) || temp_directly_read(folded, temp)
            || folded.params.iter().any(|param| param.local == local) { return None; }
        // The read collector deliberately skips TensorFill's first argument.
        if folded.blocks[0].statements.iter().any(|statement| matches!(&statement.kind,
            MirStatementKind::RuntimeCall { call, .. } if call.args.iter().any(|arg|
                matches!(arg, MirOperand::Place(place) if place.base == MirPlaceBase::Local(local))))) { return None; }
        let writes = |base| folded.blocks[0].statements.iter().filter(|s| statement_destination_place(s).is_some_and(|p| p.base == base)).count();
        if writes(MirPlaceBase::Temp(temp)) != 1 || writes(MirPlaceBase::Local(local)) != 1 { return None; }
        Some((temp, local))
    }).collect();
    folded.blocks[0].statements.retain(|statement| !candidates.iter().any(|(temp, local)| {
        match &statement.kind {
            MirStatementKind::Construct { destination, aggregate } => destination.base == MirPlaceBase::Temp(*temp)
                && destination.projections.is_empty() && matches!(&aggregate.fields, MirAggregateFields::Ordered(items)
                    if aggregate.kind == MirAggregateKind::Array && items.iter().all(|item| matches!(item, MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(_)))) )),
            MirStatementKind::Assign { place, value } => place.base == MirPlaceBase::Local(*local) && place.projections.is_empty()
                && matches!(value.kind, MirValueKind::Operand(MirOperand::Temp(t)) if t == *temp),
            _ => false,
        }
    }));
}

/// A literal shape temp consumed by a folded create needs no host-side list. Limit
/// this to the shape argument of a create and to integer-only arrays; reshape
/// arguments still count as reads and therefore remain until planning supports them.
fn erase_dead_literal_shape_temps(original: &MirFunction, folded: &mut MirFunction) {
    use radix_mir::read_analysis::{
        is_pure_temp_forward, statement_destination_place, temp_directly_read,
    };
    // Conversion recovery/default metadata is outside temp_directly_read's coverage.
    if folded.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(
        &statement.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Convert(_))
    )) {
        return;
    }
    let candidates: Vec<_> = original.blocks.iter().flat_map(|b| &b.statements).filter_map(|statement| {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else { return None };
        if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorCreate) { return None; }
        let Some(MirOperand::Temp(temp)) = call.args.get(2) else { return None };
        let temp = *temp;
        if temp_directly_read(folded, temp) || folded.blocks.iter().flat_map(|b| &b.statements).any(|s| is_pure_temp_forward(s, temp)) { return None; }
        let writes: Vec<_> = folded.blocks.iter().flat_map(|b| &b.statements).filter(|s| statement_destination_place(s).is_some_and(|p| p.base == MirPlaceBase::Temp(temp))).collect();
        if !matches!(writes.as_slice(), [MirStatement { kind: MirStatementKind::Construct { destination, aggregate }, .. }]
            if destination.projections.is_empty() && aggregate.kind == MirAggregateKind::Array
            && matches!(&aggregate.fields, MirAggregateFields::Ordered(items) if items.iter().all(|item| matches!(item, MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(_))))))) { return None; }
        Some(temp)
    }).collect();
    for block in &mut folded.blocks {
        block.statements.retain(|s| {
            !matches!(&s.kind, MirStatementKind::Construct { destination, .. }
            if matches!(destination.base, MirPlaceBase::Temp(temp) if candidates.contains(&temp)))
        });
    }
}

/// Gather shape-result locals before rewriting, validating traced create/from-flat result dims.
/// Also record statically checked forwarded resident-view locals with their logical dimensions;
/// this does not erase or admit the reshape. Untraceable destinations are skipped here and
/// handled by the rewrite; repeated shape-result locals overwrite earlier sources. This map
/// supplies identities, not a data-flow proof.
fn resolve_shape_sources(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    temp_to_local: &BTreeMap<MirTempId, MirLocalId>,
) -> Result<BTreeMap<MirLocalId, ShapeSource>, ShapeFoldError> {
    let mut shape_sources: BTreeMap<MirLocalId, ShapeSource> = BTreeMap::new();
    // Record the logical dimensions of a statically checked resident view without
    // removing its reshape. Planning must still prove and implement zero-copy use.
    for view in radix_mir::resident_view::static_resident_views(function, validation) {
        let Some(local) = view.local else {
            continue;
        };
        let Some(dims) = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| {
                if !view.is_view_statement(statement) {
                    return None;
                }
                match &statement.kind {
                    MirStatementKind::RuntimeCall { call, .. } => {
                        tensor_literal_dims(call.return_ty, validation)
                    }
                    _ => None,
                }
            })
        else {
            continue;
        };
        shape_sources.insert(
            local,
            ShapeSource {
                dims,
                source_receiver: Some(local),
            },
        );
    }
    for block in &function.blocks {
        for statement in &block.statements {
            let Some(op) = radix_mir::collection_ops::statement_collection_op(statement) else {
                continue;
            };
            let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
                continue;
            };
            let Some(local) = destination_local_traced(destination.as_ref(), temp_to_local) else {
                continue;
            };
            match op {
                MirCollectionOp::TensorShape => {
                    let dims = shape_receiver_dims(call, function, validation)?;
                    shape_sources.insert(
                        local,
                        ShapeSource {
                            dims,
                            source_receiver: call
                                .args
                                .first()
                                .and_then(radix_mir::read_analysis::operand_local),
                        },
                    );
                }
                MirCollectionOp::TensorCreate | MirCollectionOp::TensorFromFlat => {
                    // Fail closed here for a destination with no literal shape.
                    // The create/from-flat folds re-resolve the dims from the
                    // same return type, and only a `magnitudines()` result is
                    // ever consulted as a shape source, so these ops record no
                    // entry.
                    tensor_literal_dims(call.return_ty, validation).ok_or_else(|| {
                        ShapeFoldError::new(
                            ShapeFoldKind::NonStaticShapeDestination,
                            format!(
                                "shape-construction destination local {} has no literal \
                                 tensor shape (dynamic shape is not device-expressible)",
                                local.0
                            ),
                        )
                    })?;
                }
                _ => {}
            }
        }
    }
    Ok(shape_sources)
}

/// Fold every selected device-resident function in one validated MIR program.
///
/// The caller supplies the complete device-kernel identity set because some
/// device kernels are ordinary compute functions while others are generated
/// companions or training-step functions. Every selected function is visited
/// in program-vector order; IDs absent from the program are ignored. Expansion/shift rewrites
/// can change functions even without shape-construction calls. Shape reports are discarded.
/// If no body changes, a clone of the original token is returned; otherwise the entire cloned
/// program is validated with `ValidatedMir::new` against a clone of its original context.
///
/// # Errors
/// Returns the first fail-closed [`ShapeFoldError`] from a selected function,
/// or when the resulting folded program no longer validates. Revalidation messages are joined
/// into a `NotDeviceMaterializable` error. This does not derive a kernel plan or prove support
/// for a particular backend; the original validated token remains unchanged.
///
/// # Panics
/// Inherits [`fold_static_shapes`]'s arena and fresh-ID preconditions for helper rewrites.
pub fn fold_validated_device_program<'a>(
    validated: &ValidatedMir<'a>,
    device_function_ids: &BTreeSet<MirFunctionId>,
) -> Result<ValidatedMir<'a>, ShapeFoldError> {
    let mut program = validated.program().clone();
    let mut changed = false;
    for function in &mut program.functions {
        if !device_function_ids.contains(&function.id) {
            continue;
        }
        let outcome = fold_static_shapes(function, validated.validation())?;
        changed |= outcome.function != *function;
        *function = outcome.function;
    }
    if !changed {
        return Ok(validated.clone());
    }
    ValidatedMir::new(program, validated.validation().clone()).map_err(|errors| {
        ShapeFoldError::new(
            ShapeFoldKind::NotDeviceMaterializable,
            format!(
                "device shape fold produced invalid MIR: {}",
                errors
                    .iter()
                    .map(|error| error.message.as_str())
                    .collect::<Vec<_>>()
                    .join(" | ")
            ),
        )
    })
}

/// Admit a device-resident function for device materialization: fold its
/// shape construction and verify the folded body lowers through the shared
/// plan surface.
///
/// Returns the folded function, the kernel plan it resolves to, and the
/// shape facts for later materialization. A planner result of `None` means no collection recipe
/// and becomes `CollectionKernelPlan::Elementwise`, not an admission failure. No buffers or
/// versions are allocated here, and no validated-program token is constructed.
///
/// # Errors
/// Returns [`ShapeFoldError`] when a shape op cannot fold
/// (`UnfoldableMagnitudines` / `NonStaticShapeDestination`) or the folded
/// body does not derive a kernel signature / plan (`NotDeviceMaterializable`). Expansion and
/// shift refusals also propagate. Downstream messages are retained as text, not as their original
/// structured issue fields. The context must include the device layouts needed for the signature.
///
/// # Panics
/// Inherits [`fold_static_shapes`]'s arena and fresh-ID preconditions.
pub fn admit_device_shape_materialization(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<ShapeFoldedAdmission, ShapeFoldError> {
    let outcome = fold_static_shapes(function, validation)?;
    let signature = MirKernelSignature::storage_buffer_kernel(&outcome.function, validation)
        .map_err(|error| {
            ShapeFoldError::new(
                ShapeFoldKind::NotDeviceMaterializable,
                format!("kernel signature after shape folding: {}", error.message),
            )
        })?;
    let plan =
        kernel_plan_for_function(&outcome.function, &signature, validation).map_err(|error| {
            ShapeFoldError::new(
                ShapeFoldKind::NotDeviceMaterializable,
                format!("kernel plan after shape folding: {}", error.message),
            )
        })?;
    Ok(ShapeFoldedAdmission {
        function: outcome.function,
        plan: plan.unwrap_or(CollectionKernelPlan::Elementwise),
        facts: outcome.report.facts,
    })
}

/// Rewrite one statement through the fold. Non-shape statements pass through
/// unchanged; `TensorShape` becomes a constant dims construct; `TensorCreate`
/// becomes a scalar-broadcast `TensorFill`; `TensorFromFlat` is kept (its
/// data movement) with a folded shape fact recorded.
fn fold_statement(
    statement: &MirStatement,
    shape_sources: &BTreeMap<MirLocalId, ShapeSource>,
    temp_to_local: &BTreeMap<MirTempId, MirLocalId>,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    facts: &mut Vec<FoldedShapeFact>,
) -> Result<MirStatement, ShapeFoldError> {
    let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
        return Ok(statement.clone());
    };
    let MirIntrinsic::Collection(op) = call.intrinsic else {
        return Ok(statement.clone());
    };
    match op {
        MirCollectionOp::TensorShape => {
            let traced = destination_local_traced(destination.as_ref(), temp_to_local)
                .and_then(|local| shape_sources.get(&local).map(|source| source.dims.clone()));
            let dims = match traced {
                Some(dims) => dims,
                // Temp destination (no traced source): resolve the receiver's
                // literal shape directly.
                None => shape_receiver_dims(call, function, validation)?,
            };
            let Some(place) = destination else {
                return Ok(statement.clone());
            };
            if let Some(local) = destination_local_traced(destination.as_ref(), temp_to_local) {
                facts.push(FoldedShapeFact {
                    local,
                    dims: dims.clone(),
                    element_ty: receiver_tensor_element_ty(call, function, validation)?,
                    element_count: element_count_for_dims(&dims)?,
                    source: ShapeFactSource::Magnitudines,
                });
            }
            Ok(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: place.clone(),
                    aggregate: shape_list_construct(call.return_ty, &dims),
                },
                span: statement.span,
            })
        }
        MirCollectionOp::TensorCreate => {
            // The folded fill keeps the ORIGINAL destination (a temp is
            // fine — the lowered body's copy into the traced local follows);
            // the traced local is the value identity the fold fact names.
            let traced_local = destination_local_traced(destination.as_ref(), temp_to_local);
            let Some(local) = traced_local else {
                return Err(ShapeFoldError::new(
                    ShapeFoldKind::NonStaticShapeDestination,
                    "tensor_create destination is not a local; cannot fold to a fill kernel",
                ));
            };
            let dims = tensor_literal_dims(call.return_ty, validation).ok_or_else(|| {
                ShapeFoldError::new(
                    ShapeFoldKind::NonStaticShapeDestination,
                    format!(
                        "crea destination local {} has no literal tensor shape \
                         (dynamic shape is not device-expressible)",
                        local.0
                    ),
                )
            })?;
            let fill_value = call.args.get(1).cloned().ok_or_else(|| {
                ShapeFoldError::new(
                    ShapeFoldKind::NonStaticShapeDestination,
                    format!("crea at local {} has no scalar fill operand", local.0),
                )
            })?;
            let receiver = fill_receiver_for_create(call, shape_sources, &dims);
            facts.push(FoldedShapeFact {
                local,
                dims: dims.clone(),
                element_ty: tensor_element_ty(call.return_ty, validation)?,
                element_count: element_count_for_dims(&dims)?,
                source: ShapeFactSource::Crea,
            });
            Ok(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: destination.clone(),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
                        args: vec![receiver, fill_value],
                        return_ty: call.return_ty,
                    },
                },
                span: statement.span,
            })
        }
        MirCollectionOp::TensorFromFlat => fold_tensor_from_flat(
            statement,
            destination.as_ref(),
            call,
            temp_to_local,
            validation,
            facts,
        ),
        _ => Ok(statement.clone()),
    }
}

/// Fold a `TensorFromFlat` statement: keep its data movement and record the
/// folded shape fact for the destination local.
fn fold_tensor_from_flat(
    statement: &MirStatement,
    destination: Option<&MirPlace>,
    call: &MirRuntimeCall,
    temp_to_local: &BTreeMap<MirTempId, MirLocalId>,
    validation: &MirValidationContext<'_>,
    facts: &mut Vec<FoldedShapeFact>,
) -> Result<MirStatement, ShapeFoldError> {
    let Some(local) = destination_local_traced(destination, temp_to_local) else {
        return Err(ShapeFoldError::new(
            ShapeFoldKind::NonStaticShapeDestination,
            "tensor_from_flat destination is not a local; cannot fold its shape",
        ));
    };
    let dims = tensor_literal_dims(call.return_ty, validation).ok_or_else(|| {
        ShapeFoldError::new(
            ShapeFoldKind::NonStaticShapeDestination,
            format!(
                "tensor_from_flat destination local {} has no literal tensor shape \
                 (dynamic shape is not device-expressible)",
                local.0
            ),
        )
    })?;
    facts.push(FoldedShapeFact {
        local,
        dims: dims.clone(),
        element_ty: tensor_element_ty(call.return_ty, validation)?,
        element_count: element_count_for_dims(&dims)?,
        source: ShapeFactSource::FromFlat,
    });
    Ok(statement.clone())
}

/// The MIR tensor type of a `magnitudines()` receiver, or a typed
/// `UnfoldableMagnitudines` diagnostic.
fn magnitudines_receiver_ty(
    call: &MirRuntimeCall,
    function: &MirFunction,
) -> Result<MirType, ShapeFoldError> {
    let Some(receiver) = call.args.first() else {
        return Err(ShapeFoldError::new(
            ShapeFoldKind::UnfoldableMagnitudines,
            "magnitudines() has no receiver operand",
        ));
    };
    let Some(ty) = radix_mir::local_ty::operand_local_ty(function, receiver) else {
        return Err(ShapeFoldError::new(
            ShapeFoldKind::UnfoldableMagnitudines,
            "magnitudines() receiver has no resolvable MIR type",
        ));
    };
    Ok(ty)
}

/// The literal dims of a `TensorShape` receiver, or a typed
/// `UnfoldableMagnitudines` diagnostic.
fn shape_receiver_dims(
    call: &MirRuntimeCall,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Vec<i64>, ShapeFoldError> {
    let ty = magnitudines_receiver_ty(call, function)?;
    let Some(dims) = tensor_literal_dims(ty, validation) else {
        return Err(ShapeFoldError::new(
            ShapeFoldKind::UnfoldableMagnitudines,
            "magnitudines() receiver has no literal tensor shape (dynamic shape; \
             a statically-shaped tensor is required for the device path)",
        ));
    };
    Ok(dims)
}

/// The element type of the tensor a `TensorShape` receiver holds.
fn receiver_tensor_element_ty(
    call: &MirRuntimeCall,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<MirType, ShapeFoldError> {
    tensor_element_ty(magnitudines_receiver_ty(call, function)?, validation)
}

/// The fill receiver for a folded `TensorCreate`: the shape-source tensor
/// (the tensor whose `magnitudines()` supplied the shape) when it agrees with
/// the destination's literal shape; otherwise the create's original receiver
/// (the vacua seed template).
fn fill_receiver_for_create(
    call: &MirRuntimeCall,
    shape_sources: &BTreeMap<MirLocalId, ShapeSource>,
    destination_dims: &[i64],
) -> MirOperand {
    let traced = call
        .args
        .get(2)
        .and_then(radix_mir::read_analysis::operand_local)
        .and_then(|local| shape_sources.get(&local))
        .and_then(|source| {
            if source.dims == destination_dims {
                source
                    .source_receiver
                    .map(MirPlace::local)
                    .map(MirOperand::Place)
            } else {
                None
            }
        });
    // The caller already found argument one (the scalar), so argument zero exists even if
    // tracing cannot supply a replacement. Retaining it preserves the original shape carrier.
    traced.unwrap_or_else(|| call.args[0].clone())
}

/// A constant `lista<numerus>` construct of the literal dims (the folded
/// `magnitudines()` result).
fn shape_list_construct(ty: MirType, dims: &[i64]) -> MirAggregate {
    MirAggregate {
        kind: MirAggregateKind::Array,
        ty,
        fields: MirAggregateFields::Ordered(
            dims.iter()
                .map(|&dim| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(dim))))
                .collect(),
        ),
    }
}

/// Concrete dimensions of a direct tensor type; `None` also covers aliases, non-tensors,
/// unsupported index forms, and dimensions outside `i64`, not just dynamic shapes.
fn tensor_literal_dims(ty: MirType, validation: &MirValidationContext<'_>) -> Option<Vec<i64>> {
    let Type::Tensor(_, shape) = validation.types.get(ty.semantic_id()) else {
        return None;
    };
    i64s_from_literal_index(*shape, validation.types.as_table())
}

/// The element type of a tensor type.
fn tensor_element_ty(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<MirType, ShapeFoldError> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(element, _) => Ok(MirType::semantic(*element)),
        _ => Err(ShapeFoldError::new(
            ShapeFoldKind::NonStaticShapeDestination,
            "shape destination type is not a tensor",
        )),
    }
}

/// Saturating extent product: rank zero has one element and zero extents are accepted.
/// Negative dimensions return a typed refusal; overflow clamps to `u64::MAX` rather than
/// proving a representable device allocation size.
fn element_count_for_dims(dims: &[i64]) -> Result<u64, ShapeFoldError> {
    let mut product: u64 = 1;
    for &dim in dims {
        let count = u64::try_from(dim).map_err(|_| {
            ShapeFoldError::new(
                ShapeFoldKind::NonStaticShapeDestination,
                format!(
                    "shape dimension {dim} is negative or too large for a device element count"
                ),
            )
        })?;
        product = product.saturating_mul(count);
    }
    Ok(product)
}

/// Candidate for the final dead-artifact filter: any array or tensor construct.
/// There is no provenance marker restricting this to a folded shape list or seed; actual
/// deletion additionally requires a destination local absent from the collected read set.
fn is_fold_artifact(statement: &MirStatement) -> bool {
    let MirStatementKind::Construct { aggregate, .. } = &statement.kind else {
        return false;
    };
    matches!(
        aggregate.kind,
        MirAggregateKind::Array | MirAggregateKind::Tensor
    )
}

/// Base local of a destination, or the globally recorded local copy target of a temp base.
/// `None` means no destination or no mapped temp. Projections are ignored, and the map does
/// not establish that the copy follows this particular definition; callers supply that invariant.
fn destination_local_traced(
    destination: Option<&MirPlace>,
    temp_to_local: &BTreeMap<MirTempId, MirLocalId>,
) -> Option<MirLocalId> {
    if let Some(local) = destination.and_then(radix_mir::read_analysis::place_local_base) {
        return Some(local);
    }
    let MirPlaceBase::Temp(temp) = destination?.base else {
        return None;
    };
    temp_to_local.get(&temp).copied()
}

#[cfg(test)]
#[path = "static_shape_fold_test.rs"]
mod tests;
