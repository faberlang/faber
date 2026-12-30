//! Compile canonical KIR documents for a target profile without a printer or runtime.

use crate::profile_resources::{lane_resource_elems, resource_elems};
use crate::{
    CollectionKernelPlan, KernelEmission, KernelUnit, LowerError, attention_operands,
    distributed_sum, gemv_recipe,
    grid_recipe::{GridForm, grid_form, lower_grid_kernel},
    lane::{
        LaneKernel, lower_lane_kernel_with_prelaunch, lower_single_lane_kernel_with_prelaunch,
        lower_tensor_kernel_with_prelaunch,
    },
    quantized, recipes, reduce_tail, scan,
};
use radix_kir::{Determinism, KernelTier, Program, Target, program_codec};
use radix_mir::{ValidatedMir, device::MirDeviceFunctionMetadataMap};

/// The IR-only `.fab` document header preceding the program collection.
const DOCUMENT_HEADER: &str = "+++ toml\n\n+++ sexp kir\n";

/// A kernel (or the package as a whole) could not be emitted as a KIR document.
#[derive(Debug)]
pub struct DocumentRefusal {
    /// The refusing entry, or `<package>` when no entry applies.
    pub kernel: String,
    /// The lowering or codec error.
    pub reason: String,
}

/// Serialize all classes of the supplied kernels for the selected target.
///
/// The kernel units and emission bodies must come from the same device-program
/// construction, in the same order, with matching validated MIR and metadata.
///
/// # Errors
/// Refuses empty input, mismatched counts, or any kernel that cannot lower or
/// encode for this profile. No partial document is returned.
pub fn emit_document(
    validated: &ValidatedMir<'_>,
    metadata: &MirDeviceFunctionMetadataMap,
    kernels: &[KernelUnit],
    emissions: &[KernelEmission],
    target: &Target,
    determinism: Determinism,
) -> Result<String, DocumentRefusal> {
    let package_refusal = |reason: &str| DocumentRefusal {
        kernel: "<package>".into(),
        reason: reason.into(),
    };
    if kernels.len() != emissions.len() {
        return Err(package_refusal("kernel and emission counts differ"));
    }
    let mut documents = Vec::new();
    for (unit, emission) in kernels.iter().zip(emissions) {
        let kernel_name = validated
            .validation()
            .interner
            .as_interner()
            .and_then(|interner| {
                validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| function.id == unit.function)
                    .and_then(|function| function.name)
                    .map(|symbol| interner.resolve(symbol).to_owned())
            })
            .unwrap_or_else(|| unit.entry.clone());
        let refusal = |reason| DocumentRefusal {
            kernel: kernel_name.clone(),
            reason,
        };
        let classes = lower_kernel(validated, metadata, unit, emission, target, determinism)
            .map_err(|error| refusal(error.to_string()))?;
        for program in classes {
            // Check each class here so a codec refusal retains its source entry.
            program_codec::encode_program(&program, target)
                .map_err(|error| refusal(error.to_string()))?;
            documents.push((program, target.clone()));
        }
    }
    if documents.is_empty() {
        return Err(package_refusal("no device kernels"));
    }
    let document = program_codec::encode_programs(&documents)
        .map_err(|error| package_refusal(&error.to_string()))?;
    Ok(format!("{DOCUMENT_HEADER}{document}\n"))
}

/// Lower one kernel and its generated classes for a selected target profile.
///
/// # Errors
/// Returns the selected recipe's refusal when the kernel cannot lower.
pub fn lower_kernel(
    validated: &ValidatedMir<'_>,
    metadata: &MirDeviceFunctionMetadataMap,
    unit: &KernelUnit,
    emission: &KernelEmission,
    target: &Target,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    let base_context = validated.validation();
    let restored = emission
        .types
        .clone()
        .map(radix_types::TypeTable::from_snapshot)
        .transpose()
        .map_err(|_| LowerError::Shape {
            reason: "corrupt subchain type table",
            class: crate::RefusalClass::Internal,
        })?;
    let scoped = restored.as_ref().map(|t| base_context.with_types(t));
    let context = scoped.as_ref().unwrap_or(base_context);
    let functions = &validated.program().functions;
    let types = context.types.as_table();
    let tier = metadata
        .get(&unit.function)
        .map_or(KernelTier::Default, |m| m.tier);
    let prelaunch = metadata
        .get(&unit.function)
        .and_then(|row| row.prelaunch)
        .and_then(|id| functions.iter().find(|function| function.id == id));
    if emission
        .function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(&statement.kind, radix_mir::MirStatementKind::RuntimeCall { call, .. }
            if matches!(call.intrinsic, radix_mir::MirIntrinsic::RoutedContraction(_)))
        })
    {
        if prelaunch.is_some() {
            return Err(LowerError::NotYet {
                recipe: "a routed contraction with a prelaunch",
            });
        }
        return crate::routed_contraction::lower_emission(
            &unit.entry,
            emission,
            &resource_elems(unit, types),
            target,
            tier,
            determinism,
        )
        .map(|program| vec![program]);
    }
    let (recoverable, checked_slots) = fault_slots(unit, emission, context);
    let sequential = matches!(unit.plan, CollectionKernelPlan::Elementwise)
        && !crate::lane::is_straight_line_tensor_body(&emission.function)
        && crate::lane::is_single_scalar_output(&emission.signature);
    let mut programs = match &unit.plan {
        CollectionKernelPlan::LaneGrid {
            source_resource,
            rank,
            nested_workgroup,
            group_outer_axes,
            head_axes,
        } => {
            let kernel = LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: *source_resource,
                rank: *rank,
                nested_workgroup: *nested_workgroup,
                functions,
                recoverable: &recoverable,
                checked_slots: &checked_slots,
            };
            if !head_axes.is_empty() {
                crate::lane::lower_lane_head_kernel(
                    &kernel,
                    prelaunch,
                    target,
                    tier,
                    determinism,
                    1,
                    head_axes,
                )
            } else if let Some(axes) = group_outer_axes {
                crate::lane::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
                    &kernel,
                    prelaunch,
                    target,
                    tier,
                    determinism,
                    1,
                    *axes,
                )
            } else {
                lower_lane_kernel_with_prelaunch(&kernel, prelaunch, target, tier, determinism)
            }
            .map(|program| vec![program])
        }
        CollectionKernelPlan::SingleLane => lower_single_lane_kernel_with_prelaunch(
            &LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions,
                recoverable: &recoverable,
                checked_slots: &checked_slots,
            },
            prelaunch,
            target,
            tier,
            determinism,
        )
        .map(|program| vec![program]),
        CollectionKernelPlan::Elementwise if sequential => lower_single_lane_kernel_with_prelaunch(
            &LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions,
                recoverable: &recoverable,
                checked_slots: &checked_slots,
            },
            prelaunch,
            target,
            tier,
            determinism,
        )
        .map(|program| vec![program]),
        CollectionKernelPlan::Elementwise
        | CollectionKernelPlan::Transpose(_)
        | CollectionKernelPlan::Permute(_)
        | CollectionKernelPlan::TreeReduction(_)
        | CollectionKernelPlan::AxisReduction(_) => lower_tensor_kernel_with_prelaunch(
            &LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions,
                recoverable: &recoverable,
                checked_slots: &checked_slots,
            },
            prelaunch,
            &unit.plan,
            target,
            tier,
            determinism,
        )
        .map(|program| vec![program]),
        CollectionKernelPlan::RowSoftmax(_)
        | CollectionKernelPlan::CausalMaskedSoftmax(_)
        | CollectionKernelPlan::RmsNormalization(_)
        | CollectionKernelPlan::LayerNormalization(_) => recipes::row_operands_with_prelaunch(
            emission, &unit.plan, prelaunch,
        )
        .and_then(|operands| {
            recipes::lower_row_kernel(
                &unit.entry,
                &unit.plan,
                &operands,
                &resource_elems(unit, types),
                target,
                tier,
                determinism,
            )
        }),
        CollectionKernelPlan::TiledMatMul(_) | CollectionKernelPlan::SharedInputGemv(_) => {
            // The execution images classify a product plan the same way
            // (`recipes::recipe_of_plan`): GEMV-admitted shapes take the GEMV
            // recipe, every other product takes the product recipe. Profile
            // documents must not refuse the products an image launches.
            let gemv = match &unit.plan {
                CollectionKernelPlan::SharedInputGemv(_) => true,
                CollectionKernelPlan::TiledMatMul(mm) => gemv_recipe::admit_plan(mm).is_ok(),
                _ => false,
            };
            if gemv {
                let operands = if matches!(unit.plan, CollectionKernelPlan::SharedInputGemv(_)) {
                    Ok(None)
                } else {
                    gemv_recipe::gemv_operands(emission, &unit.plan).map(Some)
                };
                operands
                    .and_then(|operands| {
                        gemv_recipe::lower_gemv_kernel(
                            &unit.entry,
                            &unit.plan,
                            operands,
                            &resource_elems(unit, types),
                            target,
                            tier,
                            determinism,
                        )
                    })
                    .map(|program| vec![program])
            } else {
                crate::product_recipe::product_operands(emission, &unit.plan).and_then(|operands| {
                    crate::product_recipe::lower_product_kernel(
                        &unit.entry,
                        &unit.plan,
                        operands,
                        None,
                        &resource_elems(unit, types),
                        target,
                        tier,
                        determinism,
                    )
                })
            }
        }
        CollectionKernelPlan::Rope(_) => {
            recipes::rope_operands(emission, &unit.plan).and_then(|operands| {
                recipes::lower_rope_kernel(
                    &unit.entry,
                    &unit.plan,
                    &operands,
                    &resource_elems(unit, types),
                    target,
                    tier,
                    determinism,
                )
            })
        }
        CollectionKernelPlan::QuantizedMatMul(_) => {
            quantized::quantized_operands(emission, &unit.plan).and_then(|operands| {
                quantized::lower_quantized_kernel(
                    &unit.entry,
                    &unit.plan,
                    &operands,
                    &resource_elems(unit, types),
                    target,
                    tier,
                    determinism,
                )
            })
        }
        CollectionKernelPlan::Scan { .. } => {
            scan::scan_operands(emission, &unit.plan, functions, context).and_then(|operands| {
                scan::lower_scan_kernel(
                    &unit.entry,
                    &unit.plan,
                    &operands,
                    &resource_elems(unit, types),
                    target,
                    tier,
                    determinism,
                )
            })
        }
        CollectionKernelPlan::BatchedAttention(_) => {
            attention_operands::attention_operands(emission, &unit.plan).and_then(|operands| {
                attention_operands::lower_attention_kernel(
                    &unit.entry,
                    &unit.plan,
                    &operands,
                    &resource_elems(unit, types),
                    target,
                    tier,
                    determinism,
                )
            })
        }
        CollectionKernelPlan::GridReduce { .. } | CollectionKernelPlan::DistributedSum(_) => {
            grid_form(emission, &unit.plan, functions, context).and_then(|form| {
                let operands = match &form {
                    GridForm::Whole(operands) | GridForm::Tail { operands, .. } => operands,
                };
                let (source_resource, rank) = match &unit.plan {
                CollectionKernelPlan::GridReduce {
                    source_resource,
                    rank,
                    ..
                } => (*source_resource, *rank),
                CollectionKernelPlan::DistributedSum(_) => (
                    Some(operands.source.and_then(|source| distributed_sum::source_ordinal(emission, source)).ok_or(
                        LowerError::NotYet {
                            recipe: "a declared distributed sum source with no storage resource",
                        },
                    )?),
                    operands.rank,
                ),
                _ => {
                    return Err(LowerError::NotYet {
                        recipe: "a plan that is not a grid reduction",
                    });
                }
            };
                match form {
                    GridForm::Whole(operands) => lower_grid_kernel(
                        &unit.entry,
                        &operands,
                        &lane_resource_elems(unit, types),
                        target,
                        tier,
                        determinism,
                    ),
                    GridForm::Tail { operands, at, .. } => reduce_tail::lower_reduce_tail(
                        &LaneKernel {
                            name: &unit.entry,
                            function: &emission.function,
                            signature: &emission.signature,
                            context,
                            domain: source_resource,
                            rank,
                            nested_workgroup: None,
                            functions,
                            recoverable: &recoverable,
                            checked_slots: &checked_slots,
                        },
                        &operands,
                        at,
                        &lane_resource_elems(unit, types),
                        target,
                        tier,
                        determinism,
                    ),
                }
            })
        }
        _ => recipes::lower_plan(&unit.plan, target, tier).map(|program| vec![program]),
    }?;
    // The recipes state constant bounds and trip counts in run-time
    // arithmetic and repeat constants across unrolled lane copies; fold the
    // literals, contract the float multiplies the tier allows, and hoist the
    // copies (see `constant_fold`).
    for program in &mut programs {
        crate::constant_fold::optimize(program);
    }
    Ok(programs)
}

/// The fault-record slots of a kernel the host reflects for its entry: the
/// recoverable constant-text throws (slot and text) and the checked run-time
/// sites (their slots, in [`radix_mir::checked_sites`] order). A KIR stage
/// reports one of these as the fault's code, and the host delivers it from
/// the same reflected table the existing body's launch uses. A kernel whose
/// body does not agree with its record's slot count has no recoverable or
/// checked slot: the lowering then names the throw or the check it cannot
/// report.
pub fn fault_slots(
    unit: &KernelUnit,
    emission: &KernelEmission,
    context: &radix_mir::MirValidationContext<'_>,
) -> (Vec<(u32, String)>, Vec<u32>) {
    let Ok(mut reflection) = radix_mir::MirKernelReflection::from_signature(
        unit.entry.as_str(),
        &emission.signature,
        context,
    ) else {
        return (Vec::new(), Vec::new());
    };
    let seeded = reflection.fault_sites.clone();
    reflection.apply_fault_sites(&emission.function, context);
    // An unchanged table is one the body did not enrich (no record, or a count
    // mismatch).
    if reflection.fault_sites == seeded {
        return (Vec::new(), Vec::new());
    }
    let recoverable = reflection
        .fault_sites
        .iter()
        .filter(|site| site.kind == radix_mir::MirFaultKind::Recoverable)
        .map(|site| (site.id, site.text.clone()))
        .collect();
    let checked = radix_mir::checked_sites(&emission.function, context.types.as_table()).len();
    let d64 = usize::from(radix_mir::d64_fault_site(&emission.function, context));
    let slots = reflection.fault_sites.len();
    let checked_slots = slots
        .checked_sub(checked + d64)
        .map(|first| first..first + checked)
        .into_iter()
        .flatten()
        .filter_map(|slot| u32::try_from(slot).ok())
        .collect();
    (recoverable, checked_slots)
}
