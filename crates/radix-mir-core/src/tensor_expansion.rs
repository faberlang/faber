//! Static axis mapping and tensor-shape witness folding for explicit device expansion.
//!
//! `TensorExpansion` maps a concrete source shape into a concrete result shape without
//! reordering source axes. Extra target axes repeat source values, and singleton source
//! axes may stretch. The mapping is consumed by validation and kernel planning; it does not
//! allocate tensor storage or perform the expansion itself.
//!
//! After specialization, `expanded(t.shape())` can use `t` as a typed shape witness rather
//! than passing a runtime shape list. The call still has two operands: values come from the
//! first and only shape facts come from the second. Type queries require the matching
//! validation arena; slot queries additionally require the owning function's declarations.
//!
//! The internal fold precedes general static-shape folding in `static_shape_fold`. It clones
//! a single-block function, rewrites recognized shape operands, and removes only consumed
//! shape producers that become unread. Multi-block functions are returned unchanged; an
//! incompatible recognized witness returns `ShapeFoldError`. Unrecognized or escaping lists
//! are left for later device admission to judge. The fold returns a bare function, not a
//! validation token; callers retain responsibility for validating transformed MIR. Semantic
//! inputs are unchanged, although element-type comparison can populate the type table's
//! equality memo. No diagnostics or I/O occur here.

use crate::literal_indexed_access::MirSlot;
use crate::shape_fold_error::{ShapeFoldError, ShapeFoldKind};
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp,
    MirConstant, MirFunction, MirIntrinsic, MirOperand, MirRuntimeCall, MirStatementKind,
    MirValidationContext, MirValueId, MirValueKind,
};
use handroll::{FxHashMap, FxHashSet};

/// Owned source-to-result axis mapping for a concrete explicit expansion.
///
/// Use `new` to establish positive extents, increasing target-axis assignments, and `u32`
/// flat-index bounds for both shapes. The public fields permit manual construction but do
/// not enforce these invariants; `index_terms` relies on them. This mapping establishes an
/// indexing relationship, not buffer ownership, strides of an arbitrary view, or a transfer.
///
/// For example, source `[2, 3]` can expand to `[2, 5, 3]` with `source_axes == [0, 2]`.
/// The inserted middle axis repeats each source row; it does not permute either source axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorExpansion {
    /// Source extents in axis order; an empty shape is a rank-zero, one-element value.
    /// Constructor results have positive extents and an element count fitting `u32`.
    pub source_shape: Vec<u64>,
    /// Expanded extents in axis order; constructor results are positive with product fitting
    /// `u32`, and an empty result shape then requires an empty source shape.
    pub result_shape: Vec<u64>,
    /// One target-axis index per source axis, strictly increasing in constructor results.
    /// Every index is in range for `result_shape`. Non-singleton extents match exactly;
    /// singleton source coordinates always read zero. Target axes not listed here repeat
    /// source values without contributing a source coordinate.
    pub source_axes: Vec<usize>,
}

/// Cost of mapping one source axis onto one target axis: zero for an exact
/// extent match, one when a singleton source axis stretches, `None` when the
/// source axis cannot map onto the target axis at all.
fn singleton_stretch(source_dim: u64, target_dim: u64) -> Option<usize> {
    if source_dim == target_dim {
        Some(0)
    } else if source_dim == 1 {
        Some(1)
    } else {
        None
    }
}

impl TensorExpansion {
    /// Find an order-preserving axis embedding, minimizing singleton stretches.
    ///
    /// Equal-cost embeddings choose the rightmost feasible target axis for each source axis
    /// in order. Extra target axes require no source axis. Empty source/target slices are
    /// allowed when an embedding exists; each empty shape has element count one. This is not
    /// right-aligned implicit broadcasting: unmatched target axes can occur in the middle.
    /// The suffix-cost grid has `(source rank + 1) * (target rank + 1)` entries; each source
    /// suffix can scan the remaining target axes for every possible target-suffix start.
    ///
    /// Returns `None` for a source rank larger than the target rank, zero extents, no compatible
    /// embedding, or any dimension/product that cannot fit the device's `u32` flat index.
    /// Neither shape is modified; successful results own copies of both.
    #[must_use]
    pub fn new(source: &[u64], target: &[u64]) -> Option<Self> {
        if source.len() > target.len() || source.contains(&0) || target.contains(&0) {
            return None;
        }
        // A suffix cost table avoids a greedy exact match stealing an axis required by a
        // later non-singleton source dimension. The sentinel means no suffix embedding.
        let impossible = usize::MAX;
        let mut costs = vec![vec![impossible; target.len() + 1]; source.len() + 1];
        costs[source.len()].fill(0);
        for source_axis in (0..source.len()).rev() {
            for first_target in (0..target.len()).rev() {
                for target_axis in first_target..target.len() {
                    let Some(stretch) = singleton_stretch(source[source_axis], target[target_axis])
                    else {
                        continue;
                    };
                    let suffix = costs[source_axis + 1][target_axis + 1];
                    if suffix != impossible {
                        costs[source_axis][first_target] =
                            costs[source_axis][first_target].min(suffix + stretch);
                    }
                }
            }
        }
        let mut remaining = costs[0][0];
        if remaining == impossible {
            return None;
        }
        // Recover an optimal embedding from right to left among candidate target axes,
        // preserving the documented tie-break without sacrificing the optimal suffix.
        let mut source_axes = Vec::with_capacity(source.len());
        let mut first_target = 0;
        for source_axis in 0..source.len() {
            let (axis, stretch) = (first_target..target.len()).rev().find_map(|axis| {
                let stretch = singleton_stretch(source[source_axis], target[axis])?;
                let suffix = costs[source_axis + 1][axis + 1];
                (suffix != impossible && suffix + stretch == remaining).then_some((axis, stretch))
            })?;
            source_axes.push(axis);
            first_target = axis + 1;
            remaining -= stretch;
        }
        // Index arithmetic must fit the device's flat-index carrier.
        source
            .iter()
            .try_fold(1_u32, |n, d| n.checked_mul(u32::try_from(*d).ok()?))?;
        target
            .iter()
            .try_fold(1_u32, |n, d| n.checked_mul(u32::try_from(*d).ok()?))?;
        Some(Self {
            source_shape: source.to_vec(),
            result_shape: target.to_vec(),
            source_axes,
        })
    }

    /// Resolve a two-argument `TensorExpand` call in typed tensor-witness or folded static form.
    ///
    /// Both value and tensor-witness operands must name unprojected locals or temporaries declared
    /// in `function`. A folded static literal shape list uses `MirConstant::Unit` as its
    /// shape-witness marker and still requires `for_static_types` to prove equal element types,
    /// positive literal shapes, and a valid `TensorExpansion::new` mapping. Ordinary shape lists
    /// must first be proven and folded: equal element counts are not shape proof. Returns `None`
    /// for another intrinsic, wrong arity, unsupported operands, missing slot types, or any
    /// failure of `for_types` / `for_static_types`. No diagnostic is emitted. The result shape
    /// comes from `call.return_ty`, not from inspecting its destination or runtime data.
    ///
    /// # Panics
    /// Panics if a resolved type or shape index ID is outside `validation`'s arenas.
    #[must_use]
    pub fn for_call(
        function: &MirFunction,
        call: &MirRuntimeCall,
        validation: &MirValidationContext<'_>,
    ) -> Option<Self> {
        if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorExpand)
            || call.args.len() != 2
        {
            return None;
        }
        // Projected operands need a projection-aware type/layout proof.
        // The static slot witness never guesses a projection's shape.
        MirSlot::from_operand(&call.args[0])?;
        let source_ty = crate::local_ty::operand_ty(function, &call.args[0])?;
        if matches!(call.args[1], MirOperand::Constant(MirConstant::Unit)) {
            return Self::for_static_types(source_ty, call.return_ty, validation);
        }
        MirSlot::from_operand(&call.args[1])?;
        let witness_ty = crate::local_ty::operand_ty(function, &call.args[1])?;
        Self::for_types(source_ty, witness_ty, call.return_ty, validation)
    }

    /// Resolve expansion from source and result tensor types without an external tensor witness.
    ///
    /// Source and result must be direct tensor types with equal element types and literal
    /// positive shapes admitted by `new`. Used for `TensorExpand` calls whose literal shape-list
    /// operand was verified and folded to the static-witness marker `MirConstant::Unit`.
    ///
    /// # Panics
    /// Panics if a supplied type or referenced shape index is outside the validation arenas.
    #[must_use]
    pub fn for_static_types(
        source_ty: crate::MirType,
        result_ty: crate::MirType,
        validation: &MirValidationContext<'_>,
    ) -> Option<Self> {
        Self::for_types(source_ty, result_ty, result_ty, validation)
    }

    /// Resolve expansion using semantic types without consulting function slots.
    ///
    /// Source and result must be direct tensor types with equal element types. All three
    /// shapes must be literal tensor shapes; witness and result dimensions must be identical.
    /// The witness element type is deliberately irrelevant because it supplies no values.
    /// Returns `None` for failed type/shape checks or an embedding rejected by `new`; layout
    /// hints are not consulted and aliases around the tensor types are not unwrapped here.
    /// Comparing source/result elements may populate the type table's equality memo without
    /// changing any semantic type rows.
    ///
    /// # Panics
    /// Panics if a supplied type or referenced shape index is outside the validation arenas.
    #[must_use]
    pub fn for_types(
        source_ty: crate::MirType,
        witness_ty: crate::MirType,
        result_ty: crate::MirType,
        validation: &MirValidationContext<'_>,
    ) -> Option<Self> {
        let (
            radix_types::Type::Tensor(source_element, _),
            radix_types::Type::Tensor(result_element, _),
        ) = (
            validation.types.get(source_ty.semantic_id()),
            validation.types.get(result_ty.semantic_id()),
        )
        else {
            return None;
        };
        if !validation.types.equals(*source_element, *result_element) {
            return None;
        }
        let source = crate::tensor_type::tensor_literal_dims(source_ty, validation).ok()?;
        let witness = crate::tensor_type::tensor_literal_dims(witness_ty, validation).ok()?;
        let target = crate::tensor_type::tensor_literal_dims(result_ty, validation).ok()?;
        if witness != target {
            return None;
        }
        Self::new(&source, &target)
    }

    /// Return row-major source-index terms in source-axis order, omitting singleton axes.
    ///
    /// Each tuple is `(target axis, target stride, target extent, source stride)`. For a flat
    /// target index `i`, its source-index contribution is
    /// `(i / target_stride % target_extent) * source_stride`. Summing terms gives the source
    /// flat index; an empty term list always selects source element zero. Both shapes are
    /// interpreted as contiguous row-major arrays. The caller must keep `i` within the result
    /// element count; these terms neither bounds-check an index nor access a buffer.
    ///
    /// # Panics
    /// May panic on malformed manually constructed mappings, including out-of-range axis
    /// indices or overflow in shape products. Values returned by `new` satisfy these bounds.
    #[must_use]
    pub fn index_terms(&self) -> Vec<(usize, u64, u64, u64)> {
        self.source_axes
            .iter()
            .enumerate()
            .filter(|(source_axis, _)| self.source_shape[*source_axis] != 1)
            .map(|(source_axis, &target_axis)| {
                (
                    target_axis,
                    self.result_shape[target_axis + 1..].iter().product(),
                    self.result_shape[target_axis],
                    self.source_shape[source_axis + 1..].iter().product(),
                )
            })
            .collect()
    }
}

#[derive(Clone)]
enum FoldedWitness {
    Tensor(MirOperand),
    StaticDims(Option<Vec<u64>>),
}

fn static_shape_array_dims(aggregate: &MirAggregate) -> Option<Option<Vec<u64>>> {
    if aggregate.kind != MirAggregateKind::Array {
        return None;
    }
    let MirAggregateFields::Ordered(items) = &aggregate.fields else {
        return None;
    };
    let mut dims = Vec::with_capacity(items.len());
    for item in items {
        let MirAggregateItem::Operand(operand) = item else {
            return None;
        };
        let dim = match operand {
            MirOperand::Constant(MirConstant::Int(value)) => u64::try_from(*value).ok(),
            MirOperand::Constant(MirConstant::UInt(value)) => Some(*value),
            _ => return None,
        };
        let Some(dim) = dim.filter(|dim| *dim > 0) else {
            return Some(None);
        };
        dims.push(dim);
    }
    Some(Some(dims))
}

fn fold_expansion_witness_candidate(
    function: &MirFunction,
    call: &MirRuntimeCall,
    witness: &FoldedWitness,
    validation: &MirValidationContext<'_>,
) -> Option<MirRuntimeCall> {
    let mut candidate = call.clone();
    match witness {
        FoldedWitness::Tensor(operand) => {
            candidate.args[1] = operand.clone();
        }
        FoldedWitness::StaticDims(dims) => {
            let dims = dims.as_ref()?;
            let return_dims =
                crate::tensor_type::tensor_literal_dims(call.return_ty, validation).ok()?;
            if return_dims != *dims {
                return None;
            }
            candidate.args[1] = MirOperand::Constant(MirConstant::Unit);
        }
    }
    TensorExpansion::for_call(function, &candidate, validation)?;
    Some(candidate)
}

fn collect_value_reads(function: &MirFunction) -> FxHashSet<MirValueId> {
    #[derive(Default)]
    struct ValueReads(FxHashSet<MirValueId>);
    impl crate::visit::MirVisitor for ValueReads {
        fn visit_operand(&mut self, operand: &MirOperand) {
            if let MirOperand::Value(id) = operand {
                self.0.insert(*id);
            }
            crate::visit::walk_operand(self, operand);
        }
    }
    let mut reads = ValueReads::default();
    crate::visit::MirVisitor::visit_function(&mut reads, function);
    reads.0
}

fn place_base_slot(base: &crate::MirPlaceBase) -> MirSlot {
    match base {
        crate::MirPlaceBase::Local(local) => MirSlot::Local(*local),
        crate::MirPlaceBase::Temp(temp) => MirSlot::Temp(*temp),
    }
}

/// Clone a function, replacing recognized `TensorShape` and static literal shape-list operands
/// with verified expansion witnesses.
///
/// Only single-block functions are analyzed. A shape slot must have exactly one unprojected
/// statement destination, no projected writes or call/mutating-intrinsic escapes, and be
/// produced by `TensorShape`, a constant positive-integer array `Construct`, or a bare `Assign`
/// forward from an earlier recognized slot. This is a straight-line syntactic proof, not general
/// alias/dominance analysis. The input must already be well-formed MIR with coherent type facts.
/// Only consumed shape producers/copies rendered unread by replacement are removed; shared/escaping
/// shape lists stay live for later device admission. Local/temp declarations and the terminator
/// are retained even when their shape-list producers become dead.
///
/// # Errors
/// Returns `ShapeFoldError` with `NotDeviceMaterializable` if a recognized expansion's tensor
/// or static-list witness does not prove an exact, static, compatible target shape. Unsupported
/// producers and multi-block functions are left unchanged rather than diagnosed here.
///
/// # Panics
/// Panics for invalid type/index IDs when checking a recognized witness, as `for_call` does.
pub fn fold_expansion_witnesses(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<MirFunction, ShapeFoldError> {
    // The fold handles straight-line shape producers only. A multi-block
    // producer needs dominance and mutation proof, not global slot guessing.
    if function.blocks.len() != 1 {
        return Ok(function.clone());
    }
    // Count every destination base (including projected writes such as `dims[0] = 99`) and
    // track slots touched by projected writes, ordinary calls, or non-expand runtime calls so a
    // mutated or escaped witness slot is never folded or erased.
    let mut definitions = FxHashMap::<MirSlot, usize>::default();
    let mut unsafe_witness_slots = FxHashSet::<MirSlot>::default();
    for statement in &function.blocks[0].statements {
        if let Some(dest) = crate::read_analysis::statement_destination_place(statement) {
            let slot = place_base_slot(&dest.base);
            *definitions.entry(slot).or_default() += 1;
            if !dest.projections.is_empty() {
                unsafe_witness_slots.insert(slot);
            }
        }
        match &statement.kind {
            MirStatementKind::Call { args, .. } => {
                for arg in args {
                    if let Some(slot) =
                        crate::read_analysis::operand_slot(arg).map(|base| place_base_slot(&base))
                    {
                        unsafe_witness_slots.insert(slot);
                    }
                }
            }
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorExpand) =>
            {
                for arg in &call.args {
                    if let Some(slot) =
                        crate::read_analysis::operand_slot(arg).map(|base| place_base_slot(&base))
                    {
                        unsafe_witness_slots.insert(slot);
                    }
                }
            }
            _ => {}
        }
    }
    if let crate::MirTerminatorKind::TryCall { args, .. } = &function.blocks[0].terminator.kind {
        for arg in args {
            if let Some(slot) =
                crate::read_analysis::operand_slot(arg).map(|base| place_base_slot(&base))
            {
                unsafe_witness_slots.insert(slot);
            }
        }
    }
    let mut witnesses = FxHashMap::<MirSlot, FoldedWitness>::default();
    let mut forwarded_shapes = FxHashMap::<MirSlot, MirSlot>::default();
    for statement in &function.blocks[0].statements {
        let Some(slot) = crate::read_analysis::statement_destination_place(statement)
            .and_then(MirSlot::from_place)
        else {
            continue;
        };
        if definitions.get(&slot) != Some(&1) || unsafe_witness_slots.contains(&slot) {
            continue;
        }
        let source = match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorShape) =>
            {
                call.args.first().cloned().map(FoldedWitness::Tensor)
            }
            MirStatementKind::Construct { aggregate, .. } => {
                static_shape_array_dims(aggregate).map(FoldedWitness::StaticDims)
            }
            MirStatementKind::Assign { value, .. } => match &value.kind {
                MirValueKind::Operand(operand) => MirSlot::from_operand(operand)
                    .and_then(|s| witnesses.get(&s))
                    .cloned(),
                _ => None,
            },
            _ => None,
        };
        if let Some(source) = source {
            if let MirStatementKind::Assign { value, .. } = &statement.kind
                && let MirValueKind::Operand(operand) = &value.kind
                && let Some(parent) = MirSlot::from_operand(operand)
            {
                forwarded_shapes.insert(slot, parent);
            }
            witnesses.insert(slot, source);
        }
    }
    // The witness replaces only the shape operand. Reading its tensor values or comparing
    // element counts would be insufficient: distinct axis shapes can have the same product.
    let mut folded = function.clone();
    let mut consumed_shapes = FxHashSet::default();
    for statement in &mut folded.blocks[0].statements {
        let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind else {
            continue;
        };
        if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorExpand) {
            continue;
        }
        let Some(shape_slot) = call.args.get(1).and_then(MirSlot::from_operand) else {
            continue;
        };
        let Some(witness) = witnesses.get(&shape_slot) else {
            continue;
        };
        let Some(candidate) = fold_expansion_witness_candidate(function, call, witness, validation)
        else {
            return Err(ShapeFoldError {
                kind: ShapeFoldKind::NotDeviceMaterializable,
                message: "tensor expansion requires a static compatible source and an exact target-shape witness".to_owned(),
            });
        };
        *call = candidate;
        let mut ancestor = Some(shape_slot);
        while let Some(slot) = ancestor {
            if !consumed_shapes.insert(slot) {
                break;
            }
            ancestor = forwarded_shapes.get(&slot).copied();
        }
    }
    // Restrict deletion to the consumed witness ancestry: unrelated shape computations may
    // still matter. Recompute reads to a fixed point because deleting a forwarding copy can
    // make its producer dead only on the next iteration.
    loop {
        let prior = folded.blocks[0].statements.len();
        let reads = folded.blocks[0]
            .statements
            .iter()
            .flat_map(crate::read_analysis::statement_read_slots)
            .chain(crate::read_analysis::terminator_read_slots(
                &folded.blocks[0].terminator.kind,
            ))
            .collect::<Vec<_>>();
        let value_reads = collect_value_reads(&folded);
        let retained = folded.blocks[0]
            .statements
            .iter()
            .filter(|statement| {
                let Some(place) = crate::read_analysis::statement_destination_place(statement)
                else {
                    return true;
                };
                let value_live = matches!(
                    &statement.kind,
                    MirStatementKind::Assign { value, .. } if value_reads.contains(&value.id)
                );
                !MirSlot::from_place(place).is_some_and(|s| consumed_shapes.contains(&s))
                    || reads.contains(&place.base)
                    || value_live
            })
            .cloned()
            .collect();
        folded.blocks[0].statements = retained;
        if folded.blocks[0].statements.len() == prior {
            break;
        }
    }
    Ok(folded)
}
