//! The GEMV recipes: from a collection-kernel plan and its emitted body to a
//! [`GemvSpec`], and to a KIR program ([`crate::gemv::build`]).
//!
//! Two plans lower: a literal-shaped matrix times vector (`TiledMatMul` with
//! `n == 1`, `m > 1`, `k > 1` and no batch) and the shared-input GEMV
//! (`SharedInputGemv`). Every other form is refused by name
//! ([`LowerError::NotYet`]) and keeps its existing body:
//!
//! * a block-scaled contraction, lowered with its scale and optional bias
//!   buffers fused into the GEMV element loads;
//! * a run-time shaped product (its class is chosen per call, so a class list
//!   needs a program for every class; the one-row, tiled and simdgroup
//!   classes arrive with the matrix products);
//! * a one-row product (`m == 1`) and a matrix product (`n > 1`);
//! * a rank-one outer update (`k == 1`), which the product recipe lowers;
//! * a batched product, a resident transposed right operand, an operand layout
//!   other than `f32`, `f16` and `bf16`, a product whose operands are windows of
//!   larger buffers, and a product inside a larger kernel body (a fused
//!   input, an epilogue).

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::gemv::{CrossLaneFold, DEFAULT_CROSS_LANE_FOLD, GemvProduct, GemvSpec, ScaledGemv};
use crate::kernel_plan::{MatMulDims, MatMulPlan};
use crate::product_recipe::ScaledBindings;
use crate::recipes::buffer_name;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_mir::{
    MirCollectionOp, MirIntrinsic, MirKernelResource, MirKernelResourceKind, MirOperand, MirPlace,
    MirPlaceBase, MirScalarLayout, MirStatementKind, MirTerminatorKind, MirValueKind,
};
use radix_types::scaled_contraction::{GroupWidth, ScaledOrientation};
use std::collections::BTreeMap;

/// The resources a direct GEMV binds, by MIR binding number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemvOperands {
    /// The `[m, k]` matrix.
    pub left: u32,
    /// The `[k]` (or `[k, 1]`) vector.
    pub right: u32,
    pub output: u32,
    /// Optional block-scaled contraction bindings.
    pub scaled: Option<ScaledBindings>,
}

/// Whether `plan` is a form this recipe takes; otherwise the form's name.
pub(crate) fn admit_plan(mm: &MatMulPlan) -> Result<(u64, u64), LowerError> {
    admit_plan_for(mm, false)
}

fn admit_plan_for(mm: &MatMulPlan, is_scaled: bool) -> Result<(u64, u64), LowerError> {
    let not_yet = |recipe| LowerError::NotYet { recipe };
    let MatMulDims::Literal { m, k, n } = mm.dims else {
        return Err(not_yet(
            "a run-time shaped matrix product (its other classes are not lowered)",
        ));
    };
    if mm.batch != 1 || mm.right_batch != 1 {
        return Err(not_yet("a batched product"));
    }
    if mm.right_view.is_some() {
        return Err(not_yet("a product with a strided right operand"));
    }
    if mm.right_transposed {
        return Err(not_yet("a product with a resident transposed right"));
    }
    if m == 1 {
        return Err(not_yet("a one-row product"));
    }
    if n != 1 {
        return Err(not_yet("a matrix product"));
    }
    if k == 1 {
        return Err(not_yet("a rank-one outer update"));
    }
    if !is_scaled {
        for layout in [mm.left_layout, mm.right_layout] {
            if !matches!(
                layout,
                MirScalarLayout::F32 | MirScalarLayout::F16 | MirScalarLayout::Bf16
            ) {
                return Err(not_yet("a GEMV operand that is not f32, f16 or bf16"));
            }
        }
    }
    Ok((m, k))
}

/// The operand bindings of a direct GEMV from the body and signature it was
/// emitted from.
///
/// The body must be exactly one matrix product and the moves around it: the
/// call into a temp over two of the kernel's own resources (bound through
/// their source locals, unprojected), and the temp moved unchanged into the
/// output's source local or returned. The operands must be whole buffers of
/// the plan's extents: a window of a larger buffer is another form.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a form this recipe does not take (see the
/// module documentation); [`LowerError::Shape`] when the body or signature
/// does not match the plan.
pub fn gemv_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<GemvOperands, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "a matrix product inside a larger kernel body",
    };
    let CollectionKernelPlan::TiledMatMul(mm) = plan else {
        return Err(LowerError::NotYet {
            recipe: crate::recipes::recipe_name(plan),
        });
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    let mut product = None;
    let mut scaled: Option<radix_types::scaled_contraction::ScaledContraction> = None;
    let mut moves = Vec::new();
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::Operand(operand) => moves.push((place, operand)),
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => match &call.intrinsic {
                MirIntrinsic::Collection(MirCollectionOp::TensorMatMul) => {
                    if product.is_some() {
                        return Err(fused());
                    }
                    product = Some((
                        slot_of_place(destination).ok_or_else(fused)?,
                        call.args.as_slice(),
                    ));
                }
                MirIntrinsic::ScaledContraction(contract) => {
                    if product.is_some() {
                        return Err(fused());
                    }
                    scaled = Some((**contract).clone());
                    product = Some((
                        slot_of_place(destination).ok_or_else(fused)?,
                        call.args.as_slice(),
                    ));
                }
                _ => return Err(fused()),
            },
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
    let (m, k) = admit_plan_for(mm, scaled.is_some())?;
    let (result, args) = product.ok_or(shape("the kernel body holds no matrix product"))?;
    let (left, right, scaled_args) = match &scaled {
        None => {
            let [left, right] = args else {
                return Err(shape("a matrix product with another arity"));
            };
            (left, right, None)
        }
        Some(contract) => {
            let [peer, weights, scales, biases @ ..] = args else {
                return Err(shape("a scaled contraction with another arity"));
            };
            if biases.len() > 1 || biases.is_empty() != contract.operand.biases.is_none() {
                return Err(shape(
                    "a scaled contraction whose bias disagrees with its type",
                ));
            }
            let (left, right) = match contract.orientation {
                ScaledOrientation::Left | ScaledOrientation::TransposedLeft => (weights, peer),
                ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => {
                    (peer, weights)
                }
            };
            (
                left,
                right,
                Some((
                    contract.orientation,
                    contract.evidence.groups,
                    scales,
                    biases,
                    contract.evidence.group_width.clone(),
                )),
            )
        }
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
    for (place, operand) in &moves {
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
        return Err(LowerError::NotYet {
            recipe: "a matrix product whose result does not reach the kernel output unchanged",
        });
    }
    let signature = &emission.signature;
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let resource_of = |operand: &MirOperand| -> Result<&MirKernelResource, LowerError> {
        let local = match operand {
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            }) if projections.is_empty() => *local,
            _ => return Err(fused()),
        };
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .ok_or_else(fused)
    };
    let (left, right) = (resource_of(left)?, resource_of(right)?);
    let scaled_bindings = match scaled_args {
        None => None,
        Some((orientation, groups, scales, biases, group_width)) => {
            let scale_res = resource_of(scales)?;
            let bias_res = biases.first().map(|b| resource_of(b)).transpose()?;
            Some(ScaledBindings {
                scales: scale_res.binding,
                biases: bias_res.map(|r| r.binding),
                orientation,
                groups,
                group_width,
            })
        }
    };
    let output = &signature.output;
    // Whole buffers of the plan's extents: a window is another form.
    let whole = left.element_count == m.saturating_mul(k)
        && right.element_count == k
        && output.element_count == m;
    if !whole {
        return Err(LowerError::NotYet {
            recipe: "a matrix product over a window of a larger buffer",
        });
    }
    Ok(GemvOperands {
        left: left.binding,
        right: right.binding,
        output: output.binding,
        scaled: scaled_bindings,
    })
}

/// The element type of the resource at `binding`, as the dispatcher binds it.
fn elem_of(elems: &BTreeMap<u32, ScalarType>, binding: u32) -> Result<ScalarType, LowerError> {
    elems.get(&binding).copied().ok_or(LowerError::Shape {
        reason: "a GEMV operand whose element type is not known",
        class: crate::RefusalClass::Internal,
    })
}

/// The cross-lane order a program builds with: the recipes' default, except
/// that a deterministic program needs the defined order for its float fold.
fn cross_lane_for(determinism: Determinism) -> CrossLaneFold {
    if determinism == Determinism::Deterministic {
        CrossLaneFold::Defined
    } else {
        DEFAULT_CROSS_LANE_FOLD
    }
}

/// The GEMV spec of a plan over its operands, each typed by `elems` (MIR
/// binding to element type). A direct GEMV takes `operands`; the
/// shared-input plan carries its own bindings.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a plan or form this recipe does not take;
/// [`LowerError::Shape`] when the operands do not fit the plan.
pub fn gemv_spec(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: Option<GemvOperands>,
    elems: &BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<GemvSpec, LowerError> {
    let (input, width, products, scaled) = match plan {
        CollectionKernelPlan::SharedInputGemv(shared) => {
            if !shared.is_valid() {
                return Err(LowerError::Shape {
                    reason: "an invalid shared-input GEMV plan",
                    class: crate::RefusalClass::Internal,
                });
            }
            let mut products = Vec::with_capacity(shared.products.len());
            for product in &shared.products {
                products.push(GemvProduct {
                    weight: (buffer_name(product.weight), elem_of(elems, product.weight)?),
                    output: (buffer_name(product.output), elem_of(elems, product.output)?),
                    rows: Size::lit(product.rows),
                });
            }
            (shared.input, shared.width, products, None)
        }
        CollectionKernelPlan::TiledMatMul(mm) => {
            let operands = operands.ok_or(LowerError::Shape {
                reason: "a matrix product without its operand bindings",
                class: crate::RefusalClass::Internal,
            })?;
            let (m, k) = admit_plan_for(mm, operands.scaled.is_some())?;
            let scaled = match operands.scaled {
                None => None,
                Some(scaled) => {
                    if scaled.groups == 0 {
                        return Err(LowerError::Shape {
                            reason: "a scaled gemv with zero groups",
                            class: crate::RefusalClass::Internal,
                        });
                    }
                    let group_width = match scaled.group_width {
                        GroupWidth::Literal(w) => Some(w),
                        GroupWidth::Quotient(_) => None,
                    };
                    let biases = scaled
                        .biases
                        .map(|b| elem_of(elems, b).map(|elem| (buffer_name(b), elem)))
                        .transpose()?;
                    Some(ScaledGemv {
                        orientation: scaled.orientation,
                        scales: (buffer_name(scaled.scales), elem_of(elems, scaled.scales)?),
                        biases,
                        groups: scaled.groups,
                        group_width,
                    })
                }
            };
            (
                operands.right,
                k,
                vec![GemvProduct {
                    weight: (buffer_name(operands.left), elem_of(elems, operands.left)?),
                    output: (
                        buffer_name(operands.output),
                        elem_of(elems, operands.output)?,
                    ),
                    rows: Size::lit(m),
                }],
                scaled,
            )
        }
        other => {
            return Err(LowerError::NotYet {
                recipe: crate::recipes::recipe_name(other),
            });
        }
    };
    Ok(GemvSpec {
        name: name.to_owned(),
        input: (buffer_name(input), elem_of(elems, input)?),
        width: Size::lit(width),
        products,
        cross_lane: cross_lane_for(determinism),
        determinism,
        scaled,
    })
}

/// Lower a GEMV kernel to its KIR program.
///
/// # Errors
///
/// As [`gemv_spec`] and [`crate::gemv::build`].
pub fn lower_gemv_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: Option<GemvOperands>,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    crate::gemv::build(
        &gemv_spec(name, plan, operands, elems, determinism)?,
        target,
        tier,
    )
}
