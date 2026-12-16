//! Matrix-product kernels whose launch KIR owns: lowered by `radix-kir-lower`'s
//! product recipe, printed for the opened device's target and launched from
//! the program's own class records (design unit 6).
//!
//! A product kernel is a `TiledMatMul` plan the recipe classifier
//! ([`radix_kir_lower::recipes::recipe_of`]) routes to this family: a matrix
//! times matrix, a one-row product, a batched product (the grouped-query
//! share included), literal or run-time shaped, with an optional resident
//! transposed right operand — every `TiledMatMul` whose direct-GEMV form the
//! GEMV recipe does not take by plan. A form the recipe does not lower yet (a fused
//! body, a windowed operand, a batched product with a resident transposed
//! right) is listed in [`KirRowUnits::not_yet`] by
//! form and keeps its existing body; a kernel KIR cannot launch on this device
//! is refused by name in
//! [`KirRowUnits::refused`]. Nothing falls back to another emitter after a
//! refusal. Rank-one outer updates are lowered by the product recipe.

use super::kir_target::{
    KirPrinted, KirRowUnits, ModuleSink, kir_target_for, print_programs_classified, record_refusal,
};
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::DeviceCapabilities;
use radix_kir_lower::product_recipe::OperandRanks;
use radix_kir_lower::{KernelEmission, LowerError};
use radix_mir::{MirOperand, MirPlace, MirPlaceBase, MirStatementKind, MirType};

/// The number of axes of the tensor type `ty`, when it is a tensor of a known
/// shape.
fn tensor_rank(types: &radix::module::semantic::TypeTable, ty: MirType) -> Option<u8> {
    use radix_types::{IndexExpr, Type};
    let Type::Tensor(_, shape) = types.get(ty.semantic_id()) else {
        return None;
    };
    let rank = match types.get_index(*shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => 1,
        IndexExpr::Tuple(dims) => dims.len(),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
    };
    u8::try_from(rank).ok()
}

/// The ranks of the product's operands, from the types of the locals the
/// body's matrix call reads (the right one through its resident transpose).
fn operand_ranks(
    emission: &KernelEmission,
    types: &radix::module::semantic::TypeTable,
) -> Option<OperandRanks> {
    let function = &emission.function;
    let local_ty = |id| {
        function
            .locals
            .iter()
            .find(|local| local.id == id)
            .map(|local| local.ty)
            .or_else(|| {
                function
                    .params
                    .iter()
                    .find(|param| param.local == id)
                    .map(|param| param.ty)
            })
    };
    let operand_ty = |operand: &MirOperand| match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => local_ty(*local),
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Temp(temp),
            projections,
        }) if projections.is_empty() => function.temp_ty(*temp),
        MirOperand::Temp(temp) => function.temp_ty(*temp),
        _ => None,
    };
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            if call.intrinsic
                != radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMatMul)
            {
                continue;
            }
            let [left, right] = call.args.as_slice() else {
                return None;
            };
            return Some(OperandRanks {
                left: tensor_rank(types, operand_ty(left)?)?,
                right: tensor_rank(types, operand_ty(right)?)?,
            });
        }
    }
    None
}

/// The printed KIR class programs of every matrix-product kernel the
/// classifier routed to the product family for the opened device: a
/// `TiledMatMul` plan whose direct-GEMV form the GEMV recipe does not take,
/// so each product kernel is lowered once, by its one family.
///
/// The target is selected when the first product kernel lowers, so a program
/// without one never asks the device for a target.
///
/// # Errors
/// A product kernel with no emitted body: the image and its emissions disagree.
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_product_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    _providers_none: bool,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::CollectionKernelPlan;
    let mut out = KirRowUnits::default();
    let mut target = None;
    for unit in units {
        if !matches!(unit.plan, CollectionKernelPlan::TiledMatMul(_)) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let operands = match radix_kir_lower::product_recipe::product_operands(emission, &unit.plan)
        {
            Ok(operands) => operands,
            Err(LowerError::NotYet { recipe }) => {
                out.not_yet.push((
                    unit.entry.clone(),
                    recipe.to_owned(),
                    super::session_dispatch::DeviceRefusalClass::NotYet,
                ));
                continue;
            }
            Err(error) => {
                record_refusal(&mut out, unit.function, &unit.entry, &error, error.class());
                continue;
            }
        };
        let target = match target.get_or_insert_with(|| kir_target_for(device.0, &device.1)) {
            Ok(target) => target,
            Err(error) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    error,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        #[cfg(target_os = "macos")]
        if !_providers_none {
            target.routines = radix_kir::target::accelerate_routines();
        }
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = super::kir_target::restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = super::resource_elems(unit, unit_types);
        let ranks = operand_ranks(emission, unit_types);
        let printed = radix_kir_lower::product_recipe::product_spec(
            &unit.entry,
            &unit.plan,
            operands,
            ranks,
            &elems,
            determinism,
        )
        .and_then(|spec| radix_kir_lower::product::build_mixed_classes(&spec, target, tier));
        let printed = match printed {
            Ok(programs) => print_programs_classified(&programs, target, sink, gpu_library),
            Err(LowerError::NotYet { recipe }) => {
                out.not_yet.push((
                    unit.entry.clone(),
                    recipe.to_owned(),
                    super::session_dispatch::DeviceRefusalClass::NotYet,
                ));
                continue;
            }
            Err(error) => Err(super::kir_target::KirRefusal {
                reason: error.to_string(),
                class: error.class(),
            }),
        };
        match printed {
            Ok(classes) => {
                out.units.insert(
                    unit.entry.clone(),
                    KirPrinted {
                        function: unit.function,
                        classes,
                    },
                );
            }
            Err(reason) => record_refusal(
                &mut out,
                unit.function,
                &unit.entry,
                &reason.reason,
                reason.class,
            ),
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "kir_product_test.rs"]
mod tests;
