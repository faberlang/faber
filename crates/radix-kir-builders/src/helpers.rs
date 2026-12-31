//! Pure MIR/KIR classification and lowering helpers shared across `radix-kir-plan`,
//! `radix-kir-lane`, and `radix-kir-lower`.

use std::collections::BTreeMap;

use radix_kir::build::expr::{eq, lit_u64, select};
use radix_kir::ir::{CompareOp, Constant, Rounding};
use radix_kir::{Expr, ScalarType, Target, TargetKind};
use radix_mir_core::{
    MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirIntrinsic,
    MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTempId, MirTerminatorKind, MirType, MirValueKind,
    RUNTIME_SHAPED_ELEMENT_COUNT,
};
use radix_types::shaped_compare::ShapedCompareOp;

use crate::{LowerError, RefusalClass};

/// The default invocations of one workgroup on the CPU, AMDGCN, WGSL, and as
/// the fallback when a GPU target's workgroup budget does not permit
/// [`GPU_LANE_WORKGROUP`].
pub const LANE_WORKGROUP: u64 = 64;

/// The raised 1D lane workgroup width for NVPTX and Metal when the target's
/// workgroup budget permits it.
pub const GPU_LANE_WORKGROUP: u64 = 128;

/// The 1D lane workgroup width selected for `target`.
#[must_use]
pub fn lane_workgroup_for_target(target: &Target) -> u64 {
    match target.kind {
        TargetKind::Nvptx | TargetKind::Metal
            if u64::from(target.max_workgroup) >= GPU_LANE_WORKGROUP =>
        {
            GPU_LANE_WORKGROUP
        }
        _ => LANE_WORKGROUP,
    }
}

/// Whether `width` is a legal 1D lane workgroup width (`LANE_WORKGROUP` or `GPU_LANE_WORKGROUP`).
#[must_use]
pub const fn is_valid_lane_workgroup(width: u64) -> bool {
    width == LANE_WORKGROUP || width == GPU_LANE_WORKGROUP
}

/// Whether `op` is one of the explicit indexed gather/scatter collection ops.
#[must_use]
pub fn is_indexed_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::TensorIndexedGather | MirCollectionOp::TensorIndexedScatter
    )
}

/// Recognize the direct indices projection of an isolated top-k call.
#[must_use]
pub fn returns_indices(function: &MirFunction) -> bool {
    let [block] = function.blocks.as_slice() else {
        return false;
    };
    let [statement, tail @ ..] = block.statements.as_slice() else {
        return false;
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call,
    } = &statement.kind
    else {
        return false;
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorTopk)
        || !dest.projections.is_empty()
    {
        return false;
    }
    let mut result = dest.clone();
    result
        .projections
        .push(MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(1),
        )));
    for statement in tail {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return false;
        };
        if !place.projections.is_empty()
            || !matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if *source == result)
        {
            return false;
        }
        result = place.clone();
    }
    matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(MirOperand::Place(place))) if *place == result)
}

/// Map a MIR shaped comparison operator onto the KIR [`CompareOp`].
#[must_use]
pub const fn kir_compare_op(op: ShapedCompareOp) -> CompareOp {
    match op {
        ShapedCompareOp::Below => CompareOp::Lt,
        ShapedCompareOp::BelowEq => CompareOp::Le,
        ShapedCompareOp::Above => CompareOp::Gt,
        ShapedCompareOp::AboveEq => CompareOp::Ge,
    }
}

/// `x`, or one where `x` is zero: a divisor the printers can prove nonzero.
#[must_use]
pub fn guarded(x: Expr) -> Expr {
    select(eq(x.clone(), lit_u64(0)), lit_u64(1), x)
}

/// A MIR slot holding a whole value: a temp or a local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Slot {
    Temp(MirTempId),
    Local(MirLocalId),
}

/// The slot an unprojected place names.
#[must_use]
pub fn slot_of_place(place: &MirPlace) -> Option<Slot> {
    if !place.projections.is_empty() {
        return None;
    }
    match place.base {
        MirPlaceBase::Temp(temp) => Some(Slot::Temp(temp)),
        MirPlaceBase::Local(local) => Some(Slot::Local(local)),
    }
}

/// The slot an operand reads whole.
#[must_use]
pub fn slot_of_operand(operand: &MirOperand) -> Option<Slot> {
    match operand {
        MirOperand::Temp(temp) => Some(Slot::Temp(*temp)),
        MirOperand::Place(place) => slot_of_place(place),
        _ => None,
    }
}

/// Unprojected local referenced by an operand.
#[must_use]
pub fn operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => Some(*local),
        _ => None,
    }
}

/// Whole slot named by `place`, excluding `output`.
#[must_use]
pub fn binding_slot(place: &MirPlace, output: Option<MirLocalId>) -> Option<Slot> {
    let slot = slot_of_place(place)?;
    (!matches!(slot, Slot::Local(local) if Some(local) == output)).then_some(slot)
}

fn widenings_of(function: &MirFunction) -> BTreeMap<Slot, MirLocalId> {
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

/// The narrow local `operand` reads through a shaped widening of `function`.
#[must_use]
pub fn widened_source(function: &MirFunction, operand: &MirOperand) -> Option<MirLocalId> {
    let widenings = widenings_of(function);
    if let Some(source) = slot_of_operand(operand).and_then(|slot| widenings.get(&slot).copied()) {
        return Some(source);
    }
    radix_mir_core::resident_transpose::structural_resident_transposes(function)
        .iter()
        .find(|resident| resident.is_view_operand(operand))
        .and_then(|resident| widenings.get(&Slot::Local(resident.source)))
        .copied()
}

/// The shaped widenings of `function` whose result feeds one matrix product
/// and nothing else.
#[must_use]
pub fn product_only_widenings(function: &MirFunction) -> BTreeMap<Slot, MirLocalId> {
    let statements: Vec<&MirStatement> = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .collect();
    let residents = radix_mir_core::resident_transpose::structural_resident_transposes(function);
    statements
        .iter()
        .filter_map(|statement| {
            let (base, source) = resident_widening(statement)?;
            let slot = slot_of_place(&MirPlace {
                base: base.clone(),
                projections: Vec::new(),
            })?;
            let readers: Vec<&MirStatement> = statements
                .iter()
                .copied()
                .filter(|other| {
                    radix_mir_core::read_analysis::statement_read_slots(other).contains(&base)
                })
                .collect();
            let [reader] = readers.as_slice() else {
                return None;
            };
            let one_product = matches!(
                &reader.kind,
                MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                        ..
                    },
                    ..
                }
            ) && radix_mir_core::read_analysis::statement_read_slots(reader)
                .iter()
                .filter(|read| **read == base)
                .count()
                == 1;
            let through_view = residents.iter().any(|resident| {
                MirPlaceBase::Local(resident.source) == base && resident.is_view_statement(reader)
            });
            let returned = function.blocks.iter().any(|block| {
                radix_mir_core::read_analysis::terminator_read_slots(&block.terminator.kind)
                    .contains(&base)
            });
            ((one_product || through_view) && !returned).then_some((slot, source))
        })
        .collect()
}

/// The product-only widenings that ride their product (`f16`/`bf16` → `f32`).
#[must_use]
pub fn riding_widenings(
    function: &MirFunction,
    types: &radix_types::TypeTable,
) -> BTreeMap<Slot, MirLocalId> {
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

fn exact_widening(types: &radix_types::TypeTable, conversion: &MirConversion) -> bool {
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

/// Whether a product reads a widening that does not ride it.
#[must_use]
pub fn has_shared_product_widening(function: &MirFunction, types: &radix_types::TypeTable) -> bool {
    let all = widenings_of(function);
    let riding = riding_widenings(function, types);
    let residents = radix_mir_core::resident_transpose::structural_resident_transposes(function);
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
/// names one whole local.
#[must_use]
pub fn resident_widening(statement: &MirStatement) -> Option<(MirPlaceBase, MirLocalId)> {
    resident_widening_conversion(statement).map(|(base, source, _)| (base, source))
}

fn resident_widening_conversion(
    statement: &MirStatement,
) -> Option<(MirPlaceBase, MirLocalId, &MirConversion)> {
    let MirStatementKind::RuntimeCall {
        destination,
        call:
            MirRuntimeCall {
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
        || conversion.flavor != MirConversionFlavor::Shaped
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

/// The `(slot, (tensor local, axis))` bindings a body makes from `TensorExtent` values.
///
/// # Errors
/// Returns `fail()` if a `TensorExtent` assignment does not write a whole non-output slot.
pub fn bound_extents<'a>(
    statements: impl Iterator<Item = &'a MirStatement>,
    output: Option<MirLocalId>,
    mut fail: impl FnMut() -> LowerError,
) -> Result<BTreeMap<Slot, (MirLocalId, u32)>, LowerError> {
    let mut extents = BTreeMap::new();
    for statement in statements {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            continue;
        };
        let MirValueKind::TensorExtent { tensor, axis } = &value.kind else {
            continue;
        };
        let slot = binding_slot(place, output).ok_or_else(&mut fail)?;
        if let Some(tensor) = operand_local(tensor) {
            extents.insert(slot, (tensor, *axis));
        }
    }
    Ok(extents)
}

/// Whether `operands` matches the contiguous source axes `[axis_base..axis_base + extent_count)`.
#[must_use]
pub fn extents_are_the_sources(
    operands: &[MirOperand],
    extents: &BTreeMap<Slot, (MirLocalId, u32)>,
    source: MirLocalId,
    axis_base: u32,
    extent_count: usize,
    count: u64,
) -> bool {
    if operands.len() != extent_count {
        return false;
    }
    let axes_are_in_range = operands.iter().enumerate().all(|(index, _)| {
        u32::try_from(index)
            .ok()
            .and_then(|index| axis_base.checked_add(index))
            .is_some()
    });
    if !axes_are_in_range {
        return false;
    }
    let bound = operands.iter().enumerate().all(|(index, operand)| {
        let Some(axis) = u32::try_from(index)
            .ok()
            .and_then(|index| axis_base.checked_add(index))
        else {
            return false;
        };
        slot_of_operand(operand)
            .and_then(|slot| extents.get(&slot))
            .is_some_and(|extent| *extent == (source, axis))
    });
    let literal = || {
        operands
            .iter()
            .try_fold(1_u64, |product, operand| match operand {
                MirOperand::Constant(MirConstant::Int(extent)) => u64::try_from(*extent)
                    .ok()
                    .and_then(|extent| product.checked_mul(extent)),
                _ => None,
            })
            == Some(count)
    };
    bound || (count != RUNTIME_SHAPED_ELEMENT_COUNT && literal())
}

/// Lower a compile-time scalar constant substituted for a captured kernel parameter.
///
/// # Errors
/// Returns `LowerError::Shape` when the constant does not fit or match `ty`.
#[allow(clippy::cast_precision_loss)]
pub fn constant_capture_expr(
    constant: &MirConstant,
    ty: ScalarType,
) -> Result<(Expr, ScalarType), LowerError> {
    let shape = |reason: &'static str| LowerError::Shape {
        reason,
        class: RefusalClass::Impossible,
    };
    match (ty, constant) {
        (ScalarType::Bool, MirConstant::Bool(value)) => {
            Ok((Expr::Const(Constant::Bool(*value)), ScalarType::Bool))
        }
        (ScalarType::F32, MirConstant::Float(value)) => Ok((
            Expr::Const(Constant::Float {
                ty: ScalarType::F32,
                value: *value,
            }),
            ScalarType::F32,
        )),
        (ScalarType::F16 | ScalarType::Bf16, MirConstant::Float(value)) => {
            Ok(widened_half_constant(ty, *value))
        }
        (ScalarType::F64, MirConstant::Float(value)) => Ok((
            Expr::Const(Constant::Float {
                ty: ScalarType::F64,
                value: *value,
            }),
            ScalarType::F64,
        )),
        (ScalarType::F32, MirConstant::Int(value)) => Ok((
            Expr::Const(Constant::Float {
                ty: ScalarType::F32,
                value: *value as f64,
            }),
            ScalarType::F32,
        )),
        (ScalarType::F32, MirConstant::UInt(value)) => Ok((
            Expr::Const(Constant::Float {
                ty: ScalarType::F32,
                value: *value as f64,
            }),
            ScalarType::F32,
        )),
        (ScalarType::F16 | ScalarType::Bf16, MirConstant::Int(value)) => {
            Ok(widened_half_constant(ty, *value as f64))
        }
        (ScalarType::F16 | ScalarType::Bf16, MirConstant::UInt(value)) => {
            Ok(widened_half_constant(ty, *value as f64))
        }
        (ScalarType::F64, MirConstant::Int(value)) => Ok((
            Expr::Const(Constant::Float {
                ty: ScalarType::F64,
                value: *value as f64,
            }),
            ScalarType::F64,
        )),
        (ScalarType::F64, MirConstant::UInt(value)) => Ok((
            Expr::Const(Constant::Float {
                ty: ScalarType::F64,
                value: *value as f64,
            }),
            ScalarType::F64,
        )),
        (ty, MirConstant::Int(value)) => {
            let value = i128::from(*value);
            let range = radix_kir::semantics::integer_range(ty)
                .or_else(|| radix_kir::semantics::bits_width(ty).map(|w| (0, (1i128 << w) - 1)));
            match range {
                Some((low, high)) if (low..=high).contains(&value) => {
                    Ok((Expr::Const(Constant::Int { ty, value }), ty))
                }
                _ => Err(shape(
                    "a captured constant that does not fit its parameter type",
                )),
            }
        }
        (ty, MirConstant::UInt(value)) => {
            let value = i128::from(*value);
            let range = radix_kir::semantics::integer_range(ty)
                .or_else(|| radix_kir::semantics::bits_width(ty).map(|w| (0, (1i128 << w) - 1)));
            match range {
                Some((low, high)) if (low..=high).contains(&value) => {
                    Ok((Expr::Const(Constant::Int { ty, value }), ty))
                }
                _ => Err(shape(
                    "a captured constant that does not fit its parameter type",
                )),
            }
        }
        _ => Err(shape(
            "a captured constant that does not match its parameter type",
        )),
    }
}

fn widened_half_constant(ty: ScalarType, value: f64) -> (Expr, ScalarType) {
    let narrowed = radix_kir::semantics::f64_to_f32(value, Rounding::NearestEven);
    let value = f64::from(match ty {
        ScalarType::F16 => radix_kir::semantics::half_to_f32(radix_kir::semantics::f32_to_f16(
            narrowed,
            Rounding::NearestEven,
        )),
        ScalarType::Bf16 => radix_kir::semantics::bf16_to_f32(radix_kir::semantics::f32_to_bf16(
            narrowed,
            Rounding::NearestEven,
        )),
        _ => narrowed,
    });
    (
        Expr::Const(Constant::Float {
            ty: ScalarType::F32,
            value,
        }),
        ScalarType::F32,
    )
}
