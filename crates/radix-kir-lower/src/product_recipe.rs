//! The product recipe: from a collection-kernel plan and its emitted body to a
//! [`ProductSpec`], and to the KIR class programs ([`crate::product`]).
//!
//! A `TiledMatMul` plan lowers when its body is exactly one matrix product and
//! the moves around it, with an optional resident transpose of the right
//! operand (the physical `[N, K]` buffer, read out-major) or an admitted static
//! permutation (read with the backing buffer's element strides). Literal and
//! run-time shaped plans both lower; a run-time plan states its operands'
//! ranks ([`OperandRanks`]) because the extents it reads are axes of the
//! operand buffers. Rank-one outer updates also lower here. Every other form is refused by name
//! ([`LowerError::NotYet`]) and keeps its existing body:
//!
//! * a literal matrix times vector (`n == 1`, `m > 1`, `k > 1`) and the shared-input
//!   GEMV, which [`crate::gemv_recipe`] takes (a run-time shaped `[M, K] * [K]`
//!   product lowers here through [`crate::product`]'s direct GEMV classes);
//! * a block-scaled contraction, identified before `product_spec` sees any
//!   ordinary bindings (including the runtime GEMV route);
//! * a batched product with a resident transposed right operand;
//! * an operand layout other than `f32` and `bf16`, a product whose operands
//!   are windows of larger buffers, a launch with windowed outputs, and a
//!   product inside a larger kernel body (a fused input, an epilogue).
//!
//! A fused input or epilogue never reaches this recipe when the device program
//! is built with `split_recipes` (`crate::device_program::
//! DeviceProgramBuildOptions`): the decomposition gives the product a group of
//! its own, and the computation around it becomes elementwise kernels that
//! read and write the scratch buffers between the groups, in program order. The
//! forms above are what stays fused in a program built without it.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::kernel_plan::{MatMulDims, MatMulPlan};
use crate::product::{ProductSpec, RightLayout};
use crate::recipes::buffer_name;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_mir::{
    MirCollectionOp, MirIntrinsic, MirKernelResource, MirKernelResourceKind, MirOperand, MirPlace,
    MirPlaceBase, MirStatementKind, MirTerminatorKind,
};
use std::collections::BTreeMap;

/// The resources a product binds, by MIR binding number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProductOperands {
    pub left: u32,
    pub right: u32,
    pub output: u32,
    /// Physical addressing of the bound right buffer, including any resident view.
    pub layout: RightLayout,
}

/// The ranks of a run-time plan's operands (the number of axes each bound
/// tensor has); a literal plan needs none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperandRanks {
    pub left: u8,
    pub right: u8,
}

fn not_yet(recipe: &'static str) -> LowerError {
    LowerError::NotYet { recipe }
}

/// The scaled contraction's MIR call owns the complete lazy operand payload.
/// Until a fused consumer exists, do not resolve it to ordinary weight bindings.
pub(crate) fn refuse_scaled_contraction(emission: &KernelEmission) -> Result<(), LowerError> {
    for block in &emission.function.blocks {
        if block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::ScaledContraction(_))
            )
        }) {
            return Err(not_yet("a block-scaled contraction"));
        }
    }
    Ok(())
}

/// Where a value lives: a temp (a whole-function body writes a call into a temp and moves it on)
/// or a local (a decomposition group writes the recipe's result straight into its local).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Slot {
    Temp(radix_mir::MirTempId),
    Local(radix_mir::MirLocalId),
}

/// The slot an unprojected place names.
pub(crate) fn slot_of_place(place: &MirPlace) -> Option<Slot> {
    if !place.projections.is_empty() {
        return None;
    }
    match place.base {
        MirPlaceBase::Temp(temp) => Some(Slot::Temp(temp)),
        MirPlaceBase::Local(local) => Some(Slot::Local(local)),
    }
}

/// The slot an operand reads whole.
pub(crate) fn slot_of_operand(operand: &MirOperand) -> Option<Slot> {
    match operand {
        MirOperand::Temp(temp) => Some(Slot::Temp(*temp)),
        MirOperand::Place(place) => slot_of_place(place),
        _ => None,
    }
}

fn operand_local(operand: &MirOperand) -> Option<radix_mir::MirLocalId> {
    match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => Some(*local),
        _ => None,
    }
}

/// Whether the plan is a form this recipe takes; otherwise the form's name.
fn admit_plan(mm: &MatMulPlan) -> Result<(), LowerError> {
    if let MatMulDims::Literal { m, k, n } = mm.dims {
        if n == 1
            && m > 1
            && k > 1
            && mm.batch == 1
            && !mm.right_transposed
            && mm.right_view.is_none()
        {
            return Err(not_yet("a matrix times vector (the GEMV recipe's)"));
        }
    }
    Ok(())
}

/// The operand bindings of a product from the body and signature it was
/// emitted from.
///
/// The body must be exactly one matrix product and the moves around it: the
/// call into a temp over two operands, each a kernel resource bound through
/// its source local, the right one optionally a view of such a resource, and
/// the temp moved unchanged into the output's source local or returned. A
/// literal plan binds whole buffers, including the full backing of a view.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a form this recipe does not take (see the module
/// documentation); [`LowerError::Shape`] when the body or signature does not
/// match the plan.
pub fn product_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<ProductOperands, LowerError> {
    refuse_scaled_contraction(emission)?;
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || not_yet("a matrix product inside a larger kernel body");
    let CollectionKernelPlan::TiledMatMul(mm) = plan else {
        return Err(not_yet(crate::recipes::recipe_name(plan)));
    };
    admit_plan(mm)?;
    if !emission.signature.extra_outputs.is_empty() {
        return Err(not_yet("a matrix product with windowed outputs"));
    }
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    let view_statements = if let Some(view) = &mm.right_view {
        let chain = block
            .statements
            .iter()
            .enumerate()
            .find_map(|(index, _)| {
                crate::product_view::product_view_chain(&emission.function, index)
            })
            .ok_or_else(|| not_yet("a strided product without its MIR permutation chain"))?;
        if chain.source.base != MirPlaceBase::Local(view.source) {
            return Err(shape(
                "the strided right source of the body disagrees with the plan",
            ));
        }
        chain.statements
    } else {
        0..0
    };
    let mut product = None;
    let mut transposes: BTreeMap<Slot, &MirOperand> = BTreeMap::new();
    let mut moves = Vec::new();
    for (index, statement) in block.statements.iter().enumerate() {
        if view_statements.contains(&index) {
            continue;
        }
        match &statement.kind {
            MirStatementKind::Assign { place, value } => match &value.kind {
                radix_mir::MirValueKind::Operand(operand) => moves.push((place, operand)),
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => {
                let slot = slot_of_place(destination).ok_or_else(fused)?;
                match (&call.intrinsic, call.args.as_slice()) {
                    (MirIntrinsic::Collection(MirCollectionOp::TensorMatMul), args) => {
                        if product.is_some() {
                            return Err(fused());
                        }
                        product = Some((slot, args));
                    }
                    (MirIntrinsic::Collection(MirCollectionOp::TensorTranspose), [source]) => {
                        transposes.insert(slot, source);
                    }
                    (MirIntrinsic::TensorPermute(map), [source]) if map.as_slice() == [1, 0] => {
                        transposes.insert(slot, source);
                    }
                    _ => return Err(fused()),
                }
            }
            // The returned tuple's assembly is the ABI's output boundary: the kernel's
            // outputs are its resources, and the host reads the tuple from them.
            MirStatementKind::Construct {
                aggregate:
                    radix_mir::MirAggregate {
                        kind: radix_mir::MirAggregateKind::Tuple,
                        ..
                    },
                ..
            } => {}
            _ => return Err(fused()),
        }
    }
    let (result, args) = product.ok_or(shape("the kernel body holds no matrix product"))?;
    let [left, right] = args else {
        return Err(shape("a matrix product with another arity"));
    };
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(result);
    let output_local = emission.signature.output.source_local;
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
    );
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    // A decomposition group writes the result straight into the output's local.
    let mut stored = matches!(result, Slot::Local(local) if Some(local) == output_local);
    // A resident transpose bound to a local (`let wt <- w.transpose()`).
    let mut transposed_locals: BTreeMap<radix_mir::MirLocalId, &MirOperand> = BTreeMap::new();
    for (place, operand) in &moves {
        if let (
            MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            },
            Some(source),
        ) = (
            place,
            slot_of_operand(operand).and_then(|slot| transposes.get(&slot)),
        ) && projections.is_empty()
            && Some(*local) != output_local
        {
            transposed_locals.insert(*local, source);
            continue;
        }
        let into_output = matches!(
            place,
            MirPlace { base: MirPlaceBase::Local(local), projections }
                if projections.is_empty() && Some(*local) == output_local
        );
        if !(into_output && reads_result(operand)) {
            return Err(fused());
        }
        stored = true;
    }
    if !(stored || returned) {
        return Err(not_yet(
            "a matrix product whose result does not reach the kernel output unchanged",
        ));
    }
    let signature = &emission.signature;
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let local_resource = |local| {
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .ok_or_else(fused)
    };
    let resource_of =
        |operand: &MirOperand| local_resource(operand_local(operand).ok_or_else(fused)?);
    let left = resource_of(left)?;
    // The right operand is a resource, or the resident transpose of one.
    let transposed = slot_of_operand(right)
        .and_then(|slot| transposes.get(&slot))
        .or_else(|| operand_local(right).and_then(|local| transposed_locals.get(&local)));
    let (right, layout) = if let Some(view) = &mm.right_view {
        let layout = view
            .layout()
            .ok_or_else(|| not_yet("a strided right operand with non-uniform batch strides"))?;
        (local_resource(view.source)?, layout)
    } else {
        match transposed {
            Some(source) => (resource_of(source)?, RightLayout::OutIn),
            None => (resource_of(right)?, RightLayout::RowMajor),
        }
    };
    if (layout == RightLayout::OutIn) != mm.right_transposed {
        return Err(shape("the transpose of the body disagrees with the plan"));
    }
    if layout == RightLayout::OutIn && mm.batch != 1 {
        return Err(not_yet(
            "a batched product with a resident transposed right",
        ));
    }
    let output = &signature.output;
    if let MatMulDims::Literal { m, k, n } = mm.dims {
        let right_count = if let Some(view) = &mm.right_view {
            let dims = view.view.dims();
            let (batches, matrix) = dims.split_at(dims.len() - 2);
            let batch = batches
                .iter()
                .try_fold(1u64, |count, &dim| count.checked_mul(dim));
            let count = view.backing_count().ok_or_else(|| {
                shape("a strided right operand with an unrepresentable backing size")
            })?;
            let last = dims
                .iter()
                .try_fold(1u64, |count, &dim| count.checked_mul(dim))
                .and_then(|count| count.checked_sub(1))
                .and_then(|last| view.view.linear_element_offset(last));
            if matrix != [k, n]
                || batch != Some(mm.right_batch)
                || !last.is_some_and(|last| last < count)
            {
                return Err(shape(
                    "the strided right layout disagrees with the product shape or backing",
                ));
            }
            count
        } else {
            mm.right_batch.saturating_mul(k).saturating_mul(n)
        };
        let whole = left.element_count == mm.batch.saturating_mul(m).saturating_mul(k)
            && right.element_count == right_count
            && output.element_count == mm.batch.saturating_mul(m).saturating_mul(n);
        if !whole {
            return Err(not_yet("a matrix product over a window of a larger buffer"));
        }
    }
    Ok(ProductOperands {
        left: left.binding,
        right: right.binding,
        output: output.binding,
        layout,
    })
}

fn elem_of(elems: &BTreeMap<u32, ScalarType>, binding: u32) -> Result<ScalarType, LowerError> {
    elems.get(&binding).copied().ok_or(LowerError::Shape {
        reason: "a product operand whose element type is not known",
        class: crate::RefusalClass::Internal,
    })
}

/// The product of `axes` of `buffer`, or one with none.
fn axes_product(buffer: &str, axes: std::ops::Range<u8>) -> Size {
    axes.map(|axis| Size::extent(buffer, axis))
        .reduce(|a, b| Size::Mul(Box::new(a), Box::new(b)))
        .unwrap_or_else(|| Size::lit(1))
}

/// The product spec of a plan over its operands, each typed by `elems` (MIR
/// binding to element type). A run-time plan reads its extents from the
/// operand buffers, so it needs `ranks`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a plan this recipe does not take;
/// [`LowerError::Shape`] when the operands do not fit the plan.
pub fn product_spec(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: ProductOperands,
    ranks: Option<OperandRanks>,
    elems: &BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<ProductSpec, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let CollectionKernelPlan::TiledMatMul(mm) = plan else {
        return Err(not_yet(crate::recipes::recipe_name(plan)));
    };
    admit_plan(mm)?;
    if matches!(operands.layout, RightLayout::Strided { .. })
        && matches!(mm.dims, MatMulDims::Runtime { .. })
    {
        return Err(not_yet(crate::product::STRIDED_ADDRESS_REFUSAL));
    }
    let (left, right) = (buffer_name(operands.left), buffer_name(operands.right));
    let (m, k, n, batch, right_batch) = match mm.dims {
        MatMulDims::Literal { m, k, n } => (
            Size::lit(m),
            Size::lit(k),
            Size::lit(n),
            Size::lit(mm.batch),
            Size::lit(mm.right_batch),
        ),
        MatMulDims::Runtime { .. } => {
            let ranks = ranks.ok_or(shape("a run-time product without its operand ranks"))?;
            if ranks.left == 2 && ranks.right == 1 {
                if operands.layout == RightLayout::OutIn {
                    return Err(shape(
                        "a vector right operand cannot carry a resident transpose",
                    ));
                }
                (
                    Size::extent(&left, 0),
                    Size::extent(&left, 1),
                    Size::lit(1),
                    Size::lit(1),
                    Size::lit(1),
                )
            } else if ranks.left < 2 || ranks.right < 2 {
                return Err(not_yet("a run-time product with a vector operand"));
            } else {
                let (l, r) = (ranks.left, ranks.right);
                let (n, right_batch) = match operands.layout {
                    RightLayout::RowMajor => {
                        (Size::extent(&right, r - 1), axes_product(&right, 0..r - 2))
                    }
                    RightLayout::OutIn => {
                        if r != 2 || l != 2 {
                            return Err(not_yet(
                                "a batched product with a resident transposed right",
                            ));
                        }
                        (Size::extent(&right, 0), Size::lit(1))
                    }
                    RightLayout::Strided { .. } => {
                        return Err(not_yet(crate::product::STRIDED_ADDRESS_REFUSAL));
                    }
                };
                (
                    Size::extent(&left, l - 2),
                    Size::extent(&left, l - 1),
                    n,
                    axes_product(&left, 0..l - 2),
                    right_batch,
                )
            }
        }
    };
    // The host-routine ABI binds `m`, `k` and `n` as single extent rows of
    // the operands: the left's last two axes and the right's last. A run-time
    // spec's own sizes are exactly those extents; a literal spec keeps its
    // literal sizes and still states the axes, and a family without them (a
    // vector right operand, a resident transpose) states none.
    let gemm_extents = match (ranks, operands.layout) {
        (Some(ranks), RightLayout::RowMajor) if ranks.left >= 2 && ranks.right >= 2 => Some((
            (left.clone(), ranks.left - 2),
            (left.clone(), ranks.left - 1),
            (right.clone(), ranks.right - 1),
        )),
        _ => None,
    };
    Ok(ProductSpec {
        name: name.to_owned(),
        left: (left, elem_of(elems, operands.left)?),
        right: (right, elem_of(elems, operands.right)?),
        output: (
            buffer_name(operands.output),
            elem_of(elems, operands.output)?,
        ),
        m,
        k,
        n,
        batch,
        right_batch,
        layout: operands.layout,
        determinism,
        gemm_extents,
    })
}

/// Lower a product kernel to its KIR class programs.
///
/// # Errors
///
/// As [`product_spec`] and [`crate::product::build_classes`].
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel's facts, each read once"
)]
pub fn lower_product_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: ProductOperands,
    ranks: Option<OperandRanks>,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    crate::product::build_classes(
        &product_spec(name, plan, operands, ranks, elems, determinism)?,
        target,
        tier,
    )
}
