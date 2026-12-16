//! Every kernel kind KIR launches, selected for one device in one pass, and the
//! decision which entries of an image are KIR's before any session exists.
//!
//! [`kir_session_units`] is the whole selection a session runs when it opens
//! a device: the classifier ([`radix_kir_lower::recipes::recipe_of`]) maps
//! each kernel unit to the one recipe whose family lowers it, or refuses it
//! by name, and each family reader — row, rope, gather, scatter-add,
//! cross-entropy, GEMV,
//! quantized, product, scan, attention, grid, lane — then sees only the
//! units the classifier gave it. No reader sees another family's units, so
//! no unit's outcome, refusal or not-yet form included, depends on the order
//! the families are visited in. Every launch image owns every kernel, so the
//! session's selection is the only ownership decision; there is no second,
//! image-time selection.

use super::kir_target::{KirDevice, KirRowUnits, ModuleSink, nominal_device, record_refusal};
use radix_kir::Target;
use std::collections::{BTreeMap, BTreeSet};

/// The program a KIR selection reads: its kernel units with their emitted
/// bodies, and the MIR context those bodies are typed in.
#[derive(Clone, Copy)]
pub struct KirProgram<'a> {
    pub units: &'a [radix_kir_lower::KernelUnit],
    pub emissions: &'a BTreeMap<String, radix_kir_lower::KernelEmission>,
    /// The program's functions, to read a scan's or a reduction's term helper.
    pub functions: &'a [radix_mir::MirFunction],
    pub validation: &'a radix_mir::MirValidationContext<'a>,
    pub metadata: &'a radix_mir::device::MirDeviceFunctionMetadataMap,
}

/// What a session builds KIR programs against: how determinism is chosen, the
/// opened device, whether it is the spanned (partitioned) image, and the
/// toolchain library for a code object.
#[derive(Clone, Copy)]
pub struct KirSelection<'a> {
    pub determinism: radix_kir::Determinism,
    pub providers_none: bool,
    pub device: KirDevice,
    /// The spanned image's lane grids take the partition's lane window as a
    /// stated launch parameter (see `kir_lane`).
    pub spanned: bool,
    pub gpu_library: Option<&'a std::path::Path>,
}

/// The printed KIR programs of every kernel of `program` that KIR launches on
/// `selection`'s device, printing into `sink`.
///
/// The classifier ([`radix_kir_lower::recipes::recipe_of`]) runs once over
/// `program`'s units: each unit selects the one recipe whose family lowers
/// it, or is refused by name, so the family readers below see disjoint unit
/// lists and each unit is read exactly once. A unit's outcome — its printed
/// class programs, its refusal, or its not-yet form — is the selected
/// family's, and never depends on the order the families run in. A unit the
/// classifier refuses keeps its emitted body, named as the classifier
/// refused it.
///
/// # Errors
/// A kernel with no emitted body: the image and its emissions disagree.
pub fn kir_session_units(
    program: KirProgram<'_>,
    selection: KirSelection<'_>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::recipes::{Recipe, recipe_of};
    let KirProgram {
        units,
        emissions,
        functions,
        validation,
        metadata,
    } = program;
    let KirSelection {
        determinism,
        providers_none,
        device,
        spanned,
        gpu_library,
    } = selection;
    let types = validation.types.as_table();
    // One classification pass: each unit's one recipe, or its one refusal by
    // name. The groups are disjoint, so no family reader below can take or
    // name another family's unit, whatever order the readers run in.
    let mut rows = Vec::new();
    let mut rope = Vec::new();
    let mut gathers = Vec::new();
    let mut scatter_adds = Vec::new();
    let mut crux = Vec::new();
    let mut gemvs = Vec::new();
    let mut quantized = Vec::new();
    let mut products = Vec::new();
    let mut scans = Vec::new();
    let mut attention = Vec::new();
    let mut grids = Vec::new();
    let mut lanes = Vec::new();
    let mut kir_units = KirRowUnits::default();
    for unit in units {
        let recipe = recipe_of(unit);
        // Specialized recipes and classifier fallbacks do not have a prefix
        // publication protocol. Refuse before either can select an older
        // emitter; lane recipes apply their own shape-specific checks.
        if super::kir_lane::is_gpu_class(device.0) && !matches!(recipe, Ok(Recipe::Lane)) {
            let emission = emissions
                .get(&unit.entry)
                .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
            if let Some(error) = super::kir_lane::refuse_unadmitted_gpu(
                unit, emission, functions, validation, true, spanned,
            )? {
                record_refusal(
                    &mut kir_units,
                    unit.function,
                    &unit.entry,
                    &error,
                    error.class(),
                );
                continue;
            }
        }
        match recipe {
            Ok(Recipe::RowStats) => rows.push(unit.clone()),
            Ok(Recipe::Rope) => rope.push(unit.clone()),
            Ok(Recipe::Gather) => gathers.push(unit.clone()),
            Ok(Recipe::ScatterAdd | Recipe::Indexed) => scatter_adds.push(unit.clone()),
            Ok(
                Recipe::CruxRows
                | Recipe::IntegerCrossEntropy
                | Recipe::IntegerCrossEntropyVjp
                | Recipe::LogSumExp
                | Recipe::LogSumExpVjp
                | Recipe::Topk,
            ) => crux.push(unit.clone()),
            Ok(Recipe::Gemv) => gemvs.push(unit.clone()),
            Ok(Recipe::Quantized) => quantized.push(unit.clone()),
            Ok(Recipe::Product) => products.push(unit.clone()),
            Ok(Recipe::Scan) => scans.push(unit.clone()),
            Ok(Recipe::Attention) => attention.push(unit.clone()),
            Ok(Recipe::Grid) => grids.push(unit.clone()),
            Ok(Recipe::Lane) => lanes.push(unit.clone()),
            Err(error) => {
                // The classifier's one refusal, by name: the unit keeps its
                // emitted body, named as the classifier refused it.
                kir_units.not_yet.push((
                    unit.entry.clone(),
                    error.to_string(),
                    super::session_dispatch::DeviceRefusalClass::NotYet,
                ));
            }
        }
    }
    kir_units.absorb(super::kir_row_units(
        &rows,
        emissions,
        types,
        functions,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    kir_units.absorb(super::kir_rope_units(
        &rope,
        emissions,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    kir_units.absorb(super::kir_gather_units(
        &gathers,
        emissions,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    kir_units.absorb(super::kir_scatter_add_units(
        &scatter_adds,
        emissions,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    kir_units.absorb(super::kir_crux_entropia_units(
        &crux,
        emissions,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    kir_units.absorb(super::kir_gemv_units(
        &gemvs,
        emissions,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    // Quantized products join them: their launch is KIR's too.
    kir_units.absorb(super::kir_quantized_units(
        &quantized,
        emissions,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    // Matrix products the classifier did not give the GEMV family: tiled,
    // one-row and batched, on the same class records.
    kir_units.absorb(super::kir_product_units(
        &products,
        emissions,
        types,
        metadata,
        determinism,
        providers_none,
        device,
        gpu_library,
        sink,
    )?);
    kir_units.absorb(super::kir_scan_units(
        &scans,
        emissions,
        functions,
        validation,
        types,
        metadata,
        determinism,
        device,
        sink,
    )?);
    kir_units.absorb(super::kir_attention_units(
        &attention,
        emissions,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    // Grid reductions choose their KIR stages and scratch in the recipe.
    kir_units.absorb(super::kir_grid_units(
        &grids,
        emissions,
        functions,
        validation,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
    )?);
    // User lane kernels: lowered from their emitted body, with faults
    // delivered through the fault record.
    kir_units.absorb(super::kir_lane_units(
        &lanes,
        emissions,
        functions,
        validation,
        metadata,
        determinism,
        device,
        spanned,
        gpu_library,
        sink,
    )?);
    Ok(kir_units)
}

/// The static span of the scan or whole-grid reduction `program` holds (one unit) that KIR
/// launches on a spanned image for `target`, read from what its class programs state (a scan's
/// stages split by workgroup, a reduction's stages run on the first partition): the dry run of
/// the KIR launch, never printed to a module. `None` when KIR does not launch the kernel or the
/// target has no nominal device. Static advice reads it where the old emitter's lane-range
/// reflection used to stand in for the launch.
pub fn kir_spanned_static_span(
    program: KirProgram<'_>,
    target: &Target,
    determinism: radix_kir::Determinism,
) -> Option<super::span_plan::StaticSpan> {
    kir_spanned_static_facts(program, target, determinism).map(|(span, _, _, _, _)| span)
}

/// The static span, slab origins, rows per workgroup, lane read windows, and a
/// conservative no-buffer-reads proof for every class and stage of a
/// single-unit KIR spanned launch (dry run, never compiled to a device module).
///
/// The read windows are `None` when the launch's first stage states no lane read
/// set (it does not split lanes) and `Some` when it does, possibly empty: an
/// absent read set is not an explicitly empty one.
pub fn kir_spanned_static_facts(
    program: KirProgram<'_>,
    target: &Target,
    determinism: radix_kir::Determinism,
) -> Option<(
    super::span_plan::StaticSpan,
    Vec<radix_mir::MirSlabOriginBinding>,
    Option<u64>,
    Option<Vec<(u32, radix_kir::program::ReadWindow)>>,
    bool,
)> {
    let device = nominal_device(target)?;
    let unit = program.units.first()?;
    let entry = unit.entry.clone();
    let printed = kir_session_units(
        program,
        KirSelection {
            providers_none: false,
            determinism,
            device,
            spanned: true,
            gpu_library: None,
        },
        &mut ModuleSink::dry(),
    )
    .ok()?;
    let printed = printed.units.get(&entry)?;
    let span = super::kir_target::static_span_of_stages(
        printed
            .classes
            .iter()
            .flat_map(|(record, _)| &record.stages)
            .map(|stage| &stage.span),
    );
    let stage = printed
        .classes
        .first()
        .and_then(|(record, _)| record.stages.first());
    let origins = stage.map(stage_slab_origins).unwrap_or_default();
    let rows_per_workgroup = stage.and_then(rows_per_workgroup_of);
    let reads = stage.and_then(|stage| lane_read_windows(&stage.span));
    let no_buffer_reads = !printed.classes.is_empty()
        && printed.classes.iter().all(|(record, _)| {
            !record.stages.is_empty() && record.stages.iter().all(|stage| stage.no_buffer_reads)
        });
    Some((span, origins, rows_per_workgroup, reads, no_buffer_reads))
}

/// Lane reads keyed by the same resource-binding names as slab origins.
///
/// `None` when the stage's span states no lane read set at all: it is not a lane
/// split (an unsplit or workgroup-split launch says nothing about lane reads).
/// `Some` carries the split's read windows, empty included, so a split that
/// states no reads stays distinguishable from a launch that never split lanes.
fn lane_read_windows(
    span: &radix_kir::StageSpan,
) -> Option<Vec<(u32, radix_kir::program::ReadWindow)>> {
    let radix_kir::StageSpan::SplitLanes { reads, .. } = span else {
        return None;
    };
    Some(
        reads
            .iter()
            .filter_map(|read| {
                let radix_kir::WriteTarget::Buffer(name) = &read.target else {
                    return None;
                };
                let binding = name.strip_prefix('b')?.parse().ok()?;
                Some((binding, read.clone()))
            })
            .collect(),
    )
}

/// The slab-origin bindings a stage reflects: entries of its constants
/// block. `position` is the block's argument; its words sit at the entry's
/// offset inside it.
fn stage_slab_origins(stage: &radix_kir::StageRecord) -> Vec<radix_mir::MirSlabOriginBinding> {
    let mut origins = Vec::new();
    for binding in &stage.bindings {
        let buffers: Vec<(&str, u32)> = match &binding.source {
            radix_kir::BindingSource::Constants(block) => block
                .entries
                .iter()
                .filter_map(|entry| match &entry.value {
                    radix_kir::ConstantValue::SlabOrigin { buffer } => {
                        Some((buffer.as_str(), entry.offset))
                    }
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        for (buffer, offset_bytes) in buffers {
            if let Some(buffer_binding) = buffer
                .strip_prefix('b')
                .and_then(|rest| rest.parse::<u32>().ok())
            {
                origins.push(radix_mir::MirSlabOriginBinding {
                    buffer: buffer_binding,
                    position: binding.slot,
                    offset_bytes,
                });
            }
        }
    }
    origins
}

/// A GEMV split over workgroups owns whole output rows: its owned write's
/// bytes per unit divided by the output's element bytes is the rows per
/// workgroup the slab alignment needs. A literal unit means the facts are
/// static; anything else stays unknown.
fn rows_per_workgroup_of(stage: &radix_kir::StageRecord) -> Option<u64> {
    // Tiled writes are refused for slab placement, so they have no slab row width.
    if let radix_kir::StageSpan::SplitWorkgroups { owned, .. } = &stage.span
        && let Some(write) = owned.first()
        && let radix_kir::Size::Literal(bytes_per_unit) = write.bytes_per_unit
        && let Some(element_bytes) = element_bytes_of(&write.target, stage)
        && element_bytes > 0
        && bytes_per_unit % element_bytes == 0
    {
        Some(bytes_per_unit / element_bytes)
    } else {
        None
    }
}

/// The byte size of the value element a write target's buffer binding carries.
fn element_bytes_of(
    target: &radix_kir::WriteTarget,
    stage: &radix_kir::StageRecord,
) -> Option<u64> {
    let radix_kir::WriteTarget::Buffer(name) = target else {
        return None;
    };
    stage
        .bindings
        .iter()
        .find_map(|binding| match &binding.source {
            radix_kir::BindingSource::Param(radix_kir::BoundParam::Buffer {
                name: bound,
                elem: radix_kir::ElemType::Value(ty),
                ..
            }) if bound == name => Some(u64::from(ty.size_bytes())),
            _ => None,
        })
}

/// Refuse by name each entry of `owned` that `kir_units` does not launch.
///
/// An image carries no body for a kernel it left to KIR, so a kernel KIR does not print on
/// the opened device (a device its target table does not admit, a determinism its recipe
/// refuses, a print failure) has nothing to run: its call fails by name with the reason KIR
/// gave, and never falls to another emitter. A function already refused keeps its reason.
pub fn refuse_unlaunched_kir_owned(
    kir_units: &mut KirRowUnits,
    units: &[radix_kir_lower::KernelUnit],
    owned: &BTreeSet<String>,
) {
    for unit in units {
        if !owned.contains(&unit.entry)
            || kir_units.units.contains_key(&unit.entry)
            || kir_units
                .refused
                .iter()
                .any(|(function, _)| *function == unit.function)
        {
            continue;
        }
        let reason = kir_units
            .not_yet
            .iter()
            .find(|(entry, _, _)| *entry == unit.entry)
            .map_or_else(
                || "no KIR recipe prints a class program for it on this device".to_owned(),
                |(_, form, _)| form.clone(),
            );
        let class = kir_units
            .refusal_classes
            .get(&unit.function)
            .copied()
            .unwrap_or_else(|| {
                if kir_units
                    .not_yet
                    .iter()
                    .any(|(entry, _, _)| entry == &unit.entry)
                {
                    radix_kir_lower::RefusalClass::NotYet
                } else {
                    radix_kir_lower::RefusalClass::Impossible
                }
            });
        record_refusal(kir_units, unit.function, &unit.entry, &reason, class);
    }
}

#[cfg(test)]
#[path = "kir_units_test.rs"]
mod tests;
