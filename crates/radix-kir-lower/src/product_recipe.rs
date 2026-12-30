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
//! * a block-scaled contraction tile: [`product_operands`] resolves the lazy
//!   payload to its physical bindings (the weights on their orientation's
//!   side, the peer on the other, the scale and optional bias buffers and the
//!   group evidence in [`ScaledBindings`]), and `product_spec` lowers them
//!   (including all four orientations, literal and quotient group widths, and
//!   the runtime GEMV route) into [`ProductSpec::scaled`] for fused in-tile
//!   execution;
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
use crate::product::{BiasKind, BiasOrder, ProductBias, ProductSpec, RightLayout, ScaledProduct};
use crate::recipes::buffer_name;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_mir::{
    MirCollectionOp, MirIntrinsic, MirKernelResource, MirKernelResourceKind, MirOperand, MirPlace,
    MirPlaceBase, MirStatementKind, MirTerminatorKind, MirType,
};
use radix_types::scaled_contraction::{GroupWidth, ScaledOrientation};
use std::collections::BTreeMap;

/// The resources a product binds, by MIR binding number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductOperands {
    pub left: u32,
    /// Number of physical elements in the left resource.
    pub left_count: u64,
    pub right: u32,
    pub output: u32,
    /// Physical addressing of the bound right buffer, including any resident view.
    pub layout: RightLayout,
    /// Whether the left and the right operand reach the product through a
    /// shaped widening (`src ↠ f32`): the bound buffer is then the narrow
    /// source, and the classes widen as they load.
    pub left_widened: bool,
    pub right_widened: bool,
    /// The bindings of a block-scaled contraction: the left or right buffer
    /// (by orientation and layout) is then the physical narrow weight buffer.
    pub scaled: Option<ScaledBindings>,
    /// Optional same-shape `[batch, M, N]` or column `[N]` bias epilogue added
    /// to the product result.
    pub bias: Option<BiasBinding>,
}

/// The resource binding, shape kind, and operand order of a bias epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BiasBinding {
    pub buffer: u32,
    pub kind: BiasKind,
    pub order: BiasOrder,
}

/// The refusal for a bias addition whose shape or element type is neither
/// same-shape with the product output nor a rank-one column bias `[N]`.
pub const NON_SAME_SHAPE_BIAS_REFUSAL: &str =
    "a matrix product with a non-same-shape bias addition";

fn peel_tensor(
    types: &radix_types::TypeTable,
    ty: MirType,
) -> Option<(radix_types::TypeId, &radix_types::IndexExpr)> {
    let id = types.peel_access_marker(ty.semantic_id()).1;
    match types.get(id) {
        radix_types::Type::Tensor(elem, shape) => {
            Some((types.peel_access_marker(*elem).1, types.get_index(*shape)))
        }
        _ => None,
    }
}

fn same_tensor_type(types: &radix_types::TypeTable, a: MirType, b: MirType) -> bool {
    let (Some((a_elem, a_shape)), Some((b_elem, b_shape))) =
        (peel_tensor(types, a), peel_tensor(types, b))
    else {
        return false;
    };
    types.get(a_elem) == types.get(b_elem) && a_shape == b_shape
}

fn column_bias_type(types: &radix_types::TypeTable, bias_ty: MirType, output_ty: MirType) -> bool {
    let (Some((bias_elem, bias_shape)), Some((out_elem, out_shape))) =
        (peel_tensor(types, bias_ty), peel_tensor(types, output_ty))
    else {
        return false;
    };
    if types.get(bias_elem) != types.get(out_elem) {
        return false;
    }
    let bias_dim = match bias_shape {
        radix_types::IndexExpr::Tuple(dims) => match dims.as_slice() {
            [only] => types.get_index(*only),
            _ => return false,
        },
        other => other,
    };
    if matches!(
        bias_dim,
        radix_types::IndexExpr::Tuple(_)
            | radix_types::IndexExpr::Unspecified
            | radix_types::IndexExpr::LengthRange { .. }
            | radix_types::IndexExpr::Infer(_)
    ) {
        return false;
    }
    let radix_types::IndexExpr::Tuple(out_dims) = out_shape else {
        return false;
    };
    let Some(last_dim) = out_dims.last() else {
        return false;
    };
    out_dims.len() >= 2 && types.get_index(*last_dim) == bias_dim
}

fn classify_bias_type(
    types: &radix_types::TypeTable,
    bias_ty: MirType,
    output_ty: MirType,
    add_return_ty: MirType,
) -> Option<BiasKind> {
    if !same_tensor_type(types, add_return_ty, output_ty) {
        return None;
    }
    if same_tensor_type(types, bias_ty, output_ty) {
        return Some(BiasKind::SameShape);
    }
    if column_bias_type(types, bias_ty, output_ty) {
        return Some(BiasKind::Column);
    }
    None
}

/// The ranks of a run-time plan's operands (the number of axes each bound
/// tensor has); a literal plan needs none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperandRanks {
    pub left: u8,
    pub right: u8,
}

/// The refusal for a shaped widening feeding a product that is not an exact
/// f16 or bf16 to f32 widening.
pub const WIDENED_PRODUCT_REFUSAL: &str =
    "a matrix product over a shaped widening that is not an exact f16 or bf16 to f32 widening";

fn not_yet(recipe: &'static str) -> LowerError {
    LowerError::NotYet { recipe }
}

/// A scaled contraction's physical bindings beside the product's own: the
/// group scale and optional bias buffers, the orientation, and the proven
/// group evidence, all indexed by physical weight coordinate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScaledBindings {
    pub scales: u32,
    pub biases: Option<u32>,
    pub orientation: ScaledOrientation,
    pub groups: u64,
    /// Proven group width `K / G`, either literal or a dominating quotient.
    pub group_width: GroupWidth,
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

/// Every shaped widening of `function`: the slot it writes and the narrow
/// local it reads.
fn widenings_of(function: &radix_mir::MirFunction) -> BTreeMap<Slot, radix_mir::MirLocalId> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(resident_widening)
        .filter_map(|(base, source)| {
            slot_of_place(&MirPlace {
                base,
                projections: Vec::new(),
            })
            .map(|slot| (slot, source))
        })
        .collect()
}

/// The narrow local `operand` reads through a shaped widening of `function`,
/// when its slot is written by one, directly or through a resident transpose
/// of one (`(b ↠ f32)ᵀ`: the view has no storage of its own).
pub(crate) fn widened_source(
    function: &radix_mir::MirFunction,
    operand: &MirOperand,
) -> Option<radix_mir::MirLocalId> {
    let widenings = widenings_of(function);
    if let Some(source) = slot_of_operand(operand).and_then(|slot| widenings.get(&slot).copied()) {
        return Some(source);
    }
    radix_mir::resident_transpose::structural_resident_transposes(function)
        .iter()
        .find(|resident| resident.is_view_operand(operand))
        .and_then(|resident| widenings.get(&Slot::Local(resident.source)))
        .copied()
}

/// The shaped widenings of `function` whose result feeds one matrix product
/// and nothing else: the slot they write, and the narrow local they read.
/// Only these can ride their product, which reads the narrow buffer in their
/// place ([`riding_widenings`]); a widening that anything else reads (another
/// statement, a terminator, a second product) keeps its own stage and is
/// materialized.
pub(crate) fn product_only_widenings(
    function: &radix_mir::MirFunction,
) -> BTreeMap<Slot, radix_mir::MirLocalId> {
    let statements: Vec<&radix_mir::MirStatement> = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .collect();
    let residents = radix_mir::resident_transpose::structural_resident_transposes(function);
    statements
        .iter()
        .filter_map(|statement| {
            let (base, source) = resident_widening(statement)?;
            let slot = slot_of_place(&MirPlace {
                base: base.clone(),
                projections: Vec::new(),
            })?;
            let readers: Vec<&radix_mir::MirStatement> = statements
                .iter()
                .copied()
                .filter(|other| {
                    radix_mir::read_analysis::statement_read_slots(other).contains(&base)
                })
                .collect();
            let [reader] = readers.as_slice() else {
                return None;
            };
            let one_product = matches!(
                &reader.kind,
                MirStatementKind::RuntimeCall {
                    call: radix_mir::MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                        ..
                    },
                    ..
                }
            ) && radix_mir::read_analysis::statement_read_slots(reader)
                .iter()
                .filter(|read| **read == base)
                .count()
                == 1;
            // A resident transpose of the widened buffer (`(b ↠ f32)ᵀ`) passes
            // it on to the product, which reads the view exactly once.
            let through_view = residents.iter().any(|resident| {
                MirPlaceBase::Local(resident.source) == base && resident.is_view_statement(reader)
            });
            let returned = function.blocks.iter().any(|block| {
                radix_mir::read_analysis::terminator_read_slots(&block.terminator.kind)
                    .contains(&base)
            });
            ((one_product || through_view) && !returned).then_some((slot, source))
        })
        .collect()
}

/// The product-only widenings that ride their product: those the classes
/// apply exactly as they load ([`exact_widening`]). Any other product-only
/// widening keeps its own stage like a shared one: the product then reads
/// the widened buffer through the ordinary path.
pub(crate) fn riding_widenings(
    function: &radix_mir::MirFunction,
    types: &radix_types::TypeTable,
) -> BTreeMap<Slot, radix_mir::MirLocalId> {
    let only = product_only_widenings(function);
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| {
            let (base, source, conversion) = resident_widening_conversion(statement)?;
            let slot = slot_of_place(&MirPlace {
                base,
                projections: Vec::new(),
            })?;
            (only.contains_key(&slot) && exact_widening(types, conversion))
                .then_some((slot, source))
        })
        .collect()
}

/// Whether a shaped widening is one the product classes apply as they load:
/// an `f16` or `bf16` tensor widened exactly into `f32`.
fn exact_widening(types: &radix_types::TypeTable, conversion: &radix_mir::MirConversion) -> bool {
    use radix_types::{NumericWidth, Primitive, Type, shaped_conversion::ShapedFamily};
    let element = |ty: MirType| match radix_types::shaped_conversion::parts(types, ty.semantic_id())
    {
        Some((ShapedFamily::Tensor, elem, _)) => Some(types.get(types.peel_access_marker(elem).1)),
        _ => None,
    };
    matches!(
        (element(conversion.source_ty), element(conversion.target_ty)),
        (
            Some(Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16 | NumericWidth::BF16
            )),
            Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32))
        )
    )
}

/// Whether a product reads a widening that does not ride it: one another
/// statement also reads, or one the classes cannot apply as they load. Such
/// a widening must be published before the product, never discarded by fusion.
pub(crate) fn has_shared_product_widening(
    function: &radix_mir::MirFunction,
    types: &radix_types::TypeTable,
) -> bool {
    let all = widenings_of(function);
    let riding = riding_widenings(function, types);
    let residents = radix_mir::resident_transpose::structural_resident_transposes(function);
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return false;
            };
            if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorMatMul) {
                return false;
            }
            call.args.iter().any(|operand| {
                let slot = slot_of_operand(operand)
                    .filter(|slot| all.contains_key(slot))
                    .or_else(|| {
                        residents
                            .iter()
                            .find(|resident| resident.is_view_operand(operand))
                            .map(|resident| Slot::Local(resident.source))
                    });
                slot.is_some_and(|slot| all.contains_key(&slot) && !riding.contains_key(&slot))
            })
        })
}

/// A shaped widening (`src ↠ f32`, MIR `Convert { flavor: Shaped }`) that
/// names one whole local: the slot it writes and the local it reads. The
/// product recipe binds that local's narrow buffer and widens in the
/// fragment load; the widening statement itself emits nothing.
pub(crate) fn resident_widening(
    statement: &radix_mir::MirStatement,
) -> Option<(radix_mir::MirPlaceBase, radix_mir::MirLocalId)> {
    resident_widening_conversion(statement).map(|(base, source, _)| (base, source))
}

/// [`resident_widening`], with the conversion itself.
fn resident_widening_conversion(
    statement: &radix_mir::MirStatement,
) -> Option<(
    radix_mir::MirPlaceBase,
    radix_mir::MirLocalId,
    &radix_mir::MirConversion,
)> {
    let MirStatementKind::RuntimeCall {
        destination,
        call:
            radix_mir::MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(conversion),
                args,
                ..
            },
    } = &statement.kind
    else {
        return None;
    };
    let destination = destination.as_ref()?;
    if !destination.projections.is_empty()
        || conversion.flavor != radix_mir::MirConversionFlavor::Shaped
        || conversion.store.is_some()
        || conversion.recovery.is_some()
        || conversion.recovery_block.is_some()
        || !conversion.struct_defaults.is_empty()
    {
        return None;
    }
    let [source] = args.as_slice() else {
        return None;
    };
    operand_local(source).map(|local| (destination.base.clone(), local, conversion))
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
    let mut bias_add: Option<(Slot, &MirOperand, &MirOperand, MirType)> = None;
    let mut scaled: Option<radix_types::scaled_contraction::ScaledContraction> = None;
    let mut transposes: BTreeMap<Slot, &MirOperand> = BTreeMap::new();
    // A shaped widening of one whole buffer that nothing but the product
    // reads: the slot it writes, and the narrow buffer the product reads in
    // its place. Any other widening is a statement of its own.
    let widenings = product_only_widenings(&emission.function);
    let mut moves = Vec::new();
    for (index, statement) in block.statements.iter().enumerate() {
        if view_statements.contains(&index) {
            continue;
        }
        if let Some((base, _)) = resident_widening(statement)
            && let Some(slot) = slot_of_place(&MirPlace {
                base,
                projections: Vec::new(),
            })
            && widenings.contains_key(&slot)
        {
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
                    // The lazy operand payload: peer, physical weights, scales,
                    // then biases. Side and transpose never reorder them.
                    (MirIntrinsic::ScaledContraction(contract), args) => {
                        if product.is_some() {
                            return Err(fused());
                        }
                        scaled = Some((**contract).clone());
                        product = Some((slot, args));
                    }
                    (MirIntrinsic::Collection(MirCollectionOp::TensorTranspose), [source]) => {
                        transposes.insert(slot, source);
                    }
                    (MirIntrinsic::TensorPermute(map), [source]) if map.as_slice() == [1, 0] => {
                        transposes.insert(slot, source);
                    }
                    (MirIntrinsic::Collection(MirCollectionOp::TensorAdd), [lhs, rhs]) => {
                        if bias_add.is_some() {
                            return Err(fused());
                        }
                        bias_add = Some((slot, lhs, rhs, call.return_ty));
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
    if scaled.is_some() && bias_add.is_some() {
        return Err(fused());
    }
    // A scaled contraction's peer takes its side; the weights take the other,
    // transposed on the right when the orientation says so. A transposed left
    // has no ordinary binding yet.
    let (left, right, scaled) = match &scaled {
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
                _ => (peer, weights),
            };
            let group_width = contract.evidence.group_width.clone();
            let (orientation, groups) = (contract.orientation, contract.evidence.groups);
            (
                left,
                right,
                Some((orientation, groups, scales, biases, group_width)),
            )
        }
    };
    let (left_arg, right_arg) = (left.clone(), right.clone());
    let effective_result = bias_add.map_or(result, |(slot, _, _, _)| slot);
    let reads_result = |operand: &MirOperand| slot_of_operand(operand) == Some(effective_result);
    let output_local = emission.signature.output.source_local;
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
    );
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    // A decomposition group writes the result straight into the output's local.
    let mut stored = matches!(effective_result, Slot::Local(local) if Some(local) == output_local);
    // A resident transpose bound to a local (`let wt <- w.transpose()`).
    let mut transposed_locals: BTreeMap<radix_mir::MirLocalId, &MirOperand> = BTreeMap::new();
    // An intermediate local holding the matmul result before its bias add.
    let mut product_alias: Option<radix_mir::MirLocalId> = None;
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
        if bias_add.is_some()
            && product_alias.is_none()
            && let MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            } = place
            && projections.is_empty()
            && Some(*local) != output_local
            && slot_of_operand(operand) == Some(result)
        {
            product_alias = Some(*local);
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
    // An operand is a resource, or the shaped widening of one: the product
    // reads the narrow source and widens as it loads. The widening resolves
    // first, for a local destination (`let wa <- a ↠ f32`) as for a temp:
    // the signature binds the narrow source, never the widened slot.
    let source_of = |operand: &MirOperand| {
        slot_of_operand(operand)
            .and_then(|slot| widenings.get(&slot).copied())
            .or_else(|| operand_local(operand))
    };
    let resource_of = |operand: &MirOperand| local_resource(source_of(operand).ok_or_else(fused)?);
    let left = resource_of(left)?;
    let is_widened = |operand: &MirOperand| {
        slot_of_operand(operand).is_some_and(|slot| widenings.contains_key(&slot))
    };
    let left_widened = is_widened(&left_arg);
    // The right operand is a resource, or the resident transpose of one.
    let transposed = slot_of_operand(right)
        .and_then(|slot| transposes.get(&slot))
        .or_else(|| operand_local(right).and_then(|local| transposed_locals.get(&local)));
    // A scaled right operand's transpose is its orientation, not a MIR
    // transpose statement: the physical `[N, K]` buffer is read out-major.
    let scaled_right_transposed = scaled
        .as_ref()
        .is_some_and(|scaled| scaled.0 == ScaledOrientation::TransposedRight);
    let (right, layout) = if let Some(view) = &mm.right_view {
        let layout = view
            .layout()
            .ok_or_else(|| not_yet("a strided right operand with non-uniform batch strides"))?;
        (local_resource(view.source)?, layout)
    } else {
        match transposed {
            Some(source) => (resource_of(source)?, RightLayout::OutIn),
            None if scaled_right_transposed => (resource_of(right)?, RightLayout::OutIn),
            None => (resource_of(right)?, RightLayout::RowMajor),
        }
    };
    let right_widened =
        is_widened(&right_arg) || transposed.is_some_and(|source| is_widened(source));
    // The scale and bias buffers are whole kernel resources beside the weights;
    // the group evidence rides the bindings unchanged.
    let scaled = match scaled {
        None => None,
        Some((orientation, groups, scales, biases, group_width)) => {
            let scale_resource = local_resource(operand_local(scales).ok_or_else(fused)?)?;
            let bias_resource = biases
                .first()
                .map(|bias| local_resource(operand_local(bias).ok_or_else(fused)?))
                .transpose()?;
            Some(ScaledBindings {
                scales: scale_resource.binding,
                biases: bias_resource.map(|resource| resource.binding),
                orientation,
                groups,
                group_width,
            })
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
    let bias = match bias_add {
        None => None,
        Some((_, lhs, rhs, add_return_ty)) => {
            let is_product_slot = |operand: &MirOperand| {
                let slot = slot_of_operand(operand);
                slot == Some(result)
                    || product_alias.is_some_and(|local| slot == Some(Slot::Local(local)))
            };
            let (prod_operand, bias_operand, order) =
                match (is_product_slot(lhs), is_product_slot(rhs)) {
                    (true, false) => (lhs, rhs, BiasOrder::ProductFirst),
                    (false, true) => (rhs, lhs, BiasOrder::BiasFirst),
                    _ => return Err(fused()),
                };
            if let Some(local) = product_alias
                && slot_of_operand(prod_operand) != Some(Slot::Local(local))
            {
                return Err(fused());
            }
            let bias_local = operand_local(bias_operand).ok_or_else(fused)?;
            let bias_resource = local_resource(bias_local)?;
            if bias_resource.binding == emission.signature.output.binding {
                return Err(fused());
            }
            let kind = if let Some(snapshot) = &emission.types {
                let table = radix_types::TypeTable::from_snapshot(snapshot.clone())
                    .map_err(|_| shape("invalid type snapshot for product bias check"))?;
                classify_bias_type(
                    &table,
                    bias_resource.element_ty,
                    emission.signature.output.element_ty,
                    add_return_ty,
                )
                .ok_or_else(|| not_yet(NON_SAME_SHAPE_BIAS_REFUSAL))?
            } else if bias_resource.element_ty == emission.signature.output.element_ty
                && add_return_ty == emission.signature.output.element_ty
            {
                BiasKind::SameShape
            } else {
                return Err(not_yet(NON_SAME_SHAPE_BIAS_REFUSAL));
            };
            Some((bias_resource, kind, order))
        }
    };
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
        let left_matrix = m.saturating_mul(k);
        let left_batch = left
            .element_count
            .checked_div(left_matrix)
            .unwrap_or(mm.batch);
        let whole = left_batch > 0
            && mm.batch.is_multiple_of(left_batch)
            && left.element_count == left_batch.saturating_mul(left_matrix)
            && right.element_count == right_count
            && output.element_count == mm.batch.saturating_mul(m).saturating_mul(n);
        if !whole {
            return Err(not_yet("a matrix product over a window of a larger buffer"));
        }
        if let Some((bias_resource, kind, _)) = &bias {
            let expected_count = match kind {
                BiasKind::SameShape => output.element_count,
                BiasKind::Column => n,
            };
            if bias_resource.element_count != expected_count {
                return Err(not_yet(NON_SAME_SHAPE_BIAS_REFUSAL));
            }
        }
    }
    Ok(ProductOperands {
        left: left.binding,
        left_count: left.element_count,
        right: right.binding,
        output: output.binding,
        layout,
        left_widened,
        right_widened,
        scaled,
        bias: bias.map(|(resource, kind, order)| BiasBinding {
            buffer: resource.binding,
            kind,
            order,
        }),
    })
}

fn elem_of(elems: &BTreeMap<u32, ScalarType>, binding: u32) -> Result<ScalarType, LowerError> {
    elems.get(&binding).copied().ok_or(LowerError::Shape {
        reason: "a product operand whose element type is not known",
        class: crate::RefusalClass::Internal,
    })
}

/// Whether a product operand bound through a widening, or without one, fits
/// the exact classes: a widened operand is an f16 or bf16 buffer widened
/// exactly into the product's f32, and an unwidened one is that f32 buffer.
fn exact_operand(
    elems: &BTreeMap<u32, ScalarType>,
    binding: u32,
    widened: bool,
) -> Result<bool, LowerError> {
    let elem = elem_of(elems, binding)?;
    Ok(match widened {
        true => matches!(elem, ScalarType::F16 | ScalarType::Bf16),
        false => elem == ScalarType::F32,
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
    // A widened operand binds its narrow source, and the classes widen an
    // f16 or bf16 load exactly into an f32 product; an operand that is not
    // widened keeps the product's own f32. Two narrow operands take the
    // mixed-input MMA; one narrowed operand (the other an f32 buffer) keeps
    // the guarded classes over both element types. Any other widening keeps
    // its own kernel.
    if (operands.left_widened || operands.right_widened)
        && !(exact_operand(elems, operands.left, operands.left_widened)?
            && exact_operand(elems, operands.right, operands.right_widened)?
            && elem_of(elems, operands.output)? == ScalarType::F32)
    {
        return Err(not_yet(WIDENED_PRODUCT_REFUSAL));
    }
    let (left, right) = (buffer_name(operands.left), buffer_name(operands.right));
    let (m, k, n, batch, left_batch, right_batch) = match mm.dims {
        MatMulDims::Literal { m, k, n } => (
            Size::lit(m),
            Size::lit(k),
            Size::lit(n),
            Size::lit(mm.batch),
            Size::lit(
                operands
                    .left_count
                    .checked_div(m.saturating_mul(k))
                    .unwrap_or(mm.batch),
            ),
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
                    if l >= r {
                        axes_product(&left, 0..l - 2)
                    } else {
                        right_batch.clone()
                    },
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
    let scaled = match &operands.scaled {
        None => None,
        Some(scaled) => {
            if scaled.groups == 0 {
                return Err(shape("a scaled contraction with zero groups"));
            }
            let group_width = match &scaled.group_width {
                GroupWidth::Literal(width) => Some(*width),
                GroupWidth::Quotient(_) => None,
            };
            let biases = scaled
                .biases
                .map(|b| elem_of(elems, b).map(|elem| (buffer_name(b), elem)))
                .transpose()?;
            Some(ScaledProduct {
                orientation: scaled.orientation,
                scales: (buffer_name(scaled.scales), elem_of(elems, scaled.scales)?),
                biases,
                groups: scaled.groups,
                group_width,
            })
        }
    };
    let output_elem = elem_of(elems, operands.output)?;
    let bias = match operands.bias {
        None => None,
        Some(bias) => {
            let bias_elem = elem_of(elems, bias.buffer)?;
            if bias_elem != output_elem {
                return Err(not_yet(NON_SAME_SHAPE_BIAS_REFUSAL));
            }
            Some(ProductBias {
                buffer: (buffer_name(bias.buffer), bias_elem),
                kind: bias.kind,
                order: bias.order,
            })
        }
    };
    Ok(ProductSpec {
        name: name.to_owned(),
        left: (left, elem_of(elems, operands.left)?),
        right: (right, elem_of(elems, operands.right)?),
        output: (buffer_name(operands.output), output_elem),
        m,
        k,
        n,
        batch,
        left_batch,
        right_batch,
        layout: operands.layout,
        determinism,
        gemm_extents,
        scaled,
        bias,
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
