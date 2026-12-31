//! Pre-fork CPU device image preparation for `faber test`.
//!
//! Lowers and Cranelift-compiles a test unit's CPU KIR kernels once on the single-threaded parent
//! before forking per-case children. No CPU worker pool threads are spawned here: each child opens
//! its own `WorkerPool` session after `fork()` and attaches it to the pre-compiled image in
//! sub-millisecond time without repeating MIR-to-KIR lowering or Cranelift kernel compilation.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use crate::session::mir_diag;
use radix_device_core::backend::DeviceClass;
use radix_device_core::runtime::DeviceRuntime;
use radix_diagnostics::Diagnostic;
use radix_lexer::Interner;
use radix_mir::MirFunctionId;
use radix_mir::ValidatedMir;
use radix_mir::device::MirDeviceUnitView;
use radix_mir_clif::capability::DeviceRoute;
use radix_mir_values::dense::RecordLayout;

use crate::device::{
    CpuLaneEngine, DeviceImageBackend, EmptyReduction, ExtentArg, FaultSite, FunctionReturnShape,
    GenusArg, KirProgram, KirRowUnits, KirSelection, ModuleSink, ResourceSource,
    SessionKernelDispatcher, attach_dependency_cycle_locations, device_image_for_lowered_in,
    install_fault_sites, kir_session_units,
};
use crate::host_factory::host_error_diagnostic;
use crate::session::{AdmittedDeviceSession, identity_kernel_claims, kir_only_kernel_refusals};
use crate::system_registry::default_cpu_workers;

/// Pre-compiled CPU device image and metadata built once before `fork()` for a test unit.
///
/// Retains the strong `Arc<CpuImage>` (inside `cpu_kir_units`) so the weak entry registered in
/// [`CpuLaneEngine::shared`] stays live across all forked children and is automatically reclaimed
/// once this struct drops after all children are reaped.
pub struct PreparedCpuDeviceImage {
    artifact: Vec<u8>,
    units: Vec<radix_kir_lower::KernelUnit>,
    kir_owned: BTreeSet<String>,
    records: HashMap<radix_types::TypeId, Arc<RecordLayout>>,
    omissions: Vec<(MirFunctionId, String)>,
    prelaunch_checks: Vec<(MirFunctionId, MirFunctionId)>,
    refusals: Vec<(MirFunctionId, String)>,
    result_buffers: BTreeMap<MirFunctionId, Vec<u32>>,
    mut_params: BTreeMap<MirFunctionId, Vec<bool>>,
    param_buffers: BTreeMap<MirFunctionId, Vec<Option<u32>>>,
    extents: BTreeMap<String, Vec<ExtentArg>>,
    empty_reductions: BTreeMap<String, EmptyReduction>,
    result_layouts: BTreeMap<String, radix_mir::MirKernelResultLayout>,
    virtual_point_results: BTreeMap<String, crate::device::VirtualPointResult>,
    return_shapes: BTreeMap<MirFunctionId, FunctionReturnShape>,
    write_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneWriteMap>>,
    group_full_writes: BTreeMap<MirFunctionId, std::collections::BTreeSet<u32>>,
    read_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneReadMap>>,
    identity_sums: BTreeMap<MirFunctionId, u32>,
    cpu_kir_units: Option<KirRowUnits>,
    backward: BTreeSet<MirFunctionId>,
    claims: Vec<(MirFunctionId, MirFunctionId)>,
    fault_sites: BTreeMap<String, Vec<FaultSite>>,
    genus_layouts: BTreeMap<String, Vec<GenusArg>>,
    resource_sources: BTreeMap<String, Vec<Option<ResourceSource>>>,
    semantics: radix_kir_lower::device_semantics::DeviceSemantics,
    prepared_regions: Vec<radix_kir_lower::device_program::PreparedRegion>,
    caller_regions: BTreeMap<MirFunctionId, Vec<radix_kir_lower::device_program::PreparedRegion>>,
    interner: Interner,
    device_route: DeviceRoute,
}

impl PreparedCpuDeviceImage {
    /// Device route describing every admitted target, prelaunch check, and declined kernel for
    /// host JIT compilation.
    #[must_use]
    pub fn device_route(&self) -> &DeviceRoute {
        &self.device_route
    }

    /// Attach a freshly opened child CPU session to this pre-compiled image without repeating
    /// MIR-to-KIR lowering or Cranelift kernel compilation.
    pub fn build_dispatcher(
        &self,
        admitted: AdmittedDeviceSession,
        validated: &ValidatedMir<'_>,
    ) -> Result<Rc<RefCell<SessionKernelDispatcher>>, Vec<Diagnostic>> {
        let AdmittedDeviceSession {
            session,
            stream_chunk_bytes,
            partition_count,
            ..
        } = admitted;
        let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
            session,
            self.artifact.clone(),
            self.units.clone(),
            &self.kir_owned,
            validated.validation().types.as_table(),
            self.records.clone(),
        )
        .map_err(|error| vec![host_error_diagnostic(&error)])?;
        dispatcher
            .borrow_mut()
            .set_omissions(self.omissions.clone());
        dispatcher
            .borrow_mut()
            .set_prelaunch_checks(self.prelaunch_checks.iter().copied());
        dispatcher.borrow_mut().set_refusals(self.refusals.clone());
        dispatcher
            .borrow_mut()
            .set_result_buffers(self.result_buffers.clone());
        dispatcher
            .borrow_mut()
            .set_mut_params(self.mut_params.clone());
        dispatcher
            .borrow_mut()
            .set_param_buffers(self.param_buffers.clone());
        dispatcher.borrow_mut().set_scalars_by_buffer(false);
        dispatcher.borrow_mut().set_cuda_kir_inline(false);
        dispatcher
            .borrow_mut()
            .set_streaming(stream_chunk_bytes, partition_count);
        dispatcher.borrow_mut().set_extents(self.extents.clone());
        dispatcher
            .borrow_mut()
            .set_empty_reductions(self.empty_reductions.clone());
        dispatcher
            .borrow_mut()
            .set_result_layouts(self.result_layouts.clone());
        dispatcher
            .borrow_mut()
            .set_virtual_point_results(self.virtual_point_results.clone());
        dispatcher
            .borrow_mut()
            .set_return_shapes(self.return_shapes.clone());
        dispatcher
            .borrow_mut()
            .set_write_maps(self.write_maps.clone());
        dispatcher
            .borrow_mut()
            .set_group_full_writes(self.group_full_writes.clone());
        dispatcher
            .borrow_mut()
            .set_partition_facts(self.read_maps.clone(), self.identity_sums.clone());
        if let Some(units) = self.cpu_kir_units.clone() {
            dispatcher.borrow_mut().set_kir_units(units);
        }
        dispatcher
            .borrow_mut()
            .set_backward_functions(self.backward.clone());
        dispatcher
            .borrow_mut()
            .set_inferred_entries(self.claims.clone());
        install_fault_sites(&self.fault_sites, |entry, sites| {
            dispatcher.borrow_mut().set_fault_sites(entry, sites);
        });
        dispatcher
            .borrow_mut()
            .set_genus_layouts(self.genus_layouts.clone(), self.interner.clone());
        dispatcher
            .borrow_mut()
            .set_resource_sources(self.resource_sources.clone());
        dispatcher.borrow_mut().install_device_semantics(
            self.semantics.clone(),
            self.prepared_regions.clone(),
            self.caller_regions.clone(),
        );
        Ok(dispatcher)
    }
}

/// Lower and compile a unit's CPU KIR kernels once in the single-threaded parent without spawning
/// any `WorkerPool` threads. Refusals are checked against the selected case roots.
pub fn prepare_cpu_device_image<'b, 'a: 'b>(
    input: &Path,
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    validated: &ValidatedMir<'_>,
    workers: Option<NonZeroU32>,
    deterministic_kernels: bool,
    providers_none: bool,
    entries: &[MirFunctionId],
) -> Result<PreparedCpuDeviceImage, Vec<Diagnostic>> {
    let lowered = lowered.into();
    let worker_budget = workers
        .or_else(default_cpu_workers)
        .map_or(NonZeroUsize::MIN, |count| {
            NonZeroUsize::try_from(count).unwrap_or(NonZeroUsize::MAX)
        });
    let mut probe = radix_device_cpu::CpuRuntime::new(CpuLaneEngine::shared(), worker_budget);
    let snapshot = probe
        .discover()
        .map_err(|error| vec![host_error_diagnostic(&error)])?;
    let capabilities = snapshot
        .devices()
        .values()
        .next()
        .ok_or_else(|| vec![mir_diag(input, "CPU runtime discovered no host device")])?
        .capabilities;
    let device = (DeviceClass::Cpu, capabilities);

    let determinism = if deterministic_kernels {
        radix_kir::Determinism::Deterministic
    } else {
        radix_kir::Determinism::Bounded
    };
    let (mut image, omitted, _image_timing, _step_ids) = device_image_for_lowered_in(
        lowered,
        DeviceImageBackend::Cpu,
        None,
        determinism,
        Some(entries),
    )
    .map_err(|mut diagnostics| {
        attach_dependency_cycle_locations(&mut diagnostics, input);
        diagnostics
    })?;
    if image.kernels.is_empty() {
        return Err(vec![mir_diag(
            input,
            "no kernel of this package lowers to the CPU device",
        )]);
    }
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .ok_or_else(|| vec![mir_diag(input, "device run requires interner context")])?;

    let omissions: Vec<(MirFunctionId, String)> = omitted
        .iter()
        .map(|(id, reason)| {
            let name = validated
                .program()
                .functions
                .iter()
                .find(|function| function.id == *id)
                .and_then(|function| function.name)
                .map_or_else(
                    || id.0.to_string(),
                    |symbol| interner.resolve(symbol).to_owned(),
                );
            (
                *id,
                format!("kernel `{name}` has no device kernel: {reason}"),
            )
        })
        .collect();

    let mut cpu_kir_units: Option<KirRowUnits> = None;
    if let Some(cpu) = &image.cpu {
        let units: Vec<radix_kir_lower::KernelUnit> =
            image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
        let mut sink = ModuleSink::cpu(cpu.artifact());
        let mut kir_units = kir_session_units(
            KirProgram {
                units: &units,
                emissions: &image.emissions,
                functions: &validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: lowered.device_function_metadata,
            },
            KirSelection {
                providers_none,
                determinism,
                device,
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .map_err(|message| vec![mir_diag(input, message)])?;
        let (modules, table) = sink
            .finish_cpu(&kir_units.units, &kir_units.gather_sites)
            .map_err(|message| vec![mir_diag(input, message)])?;
        kir_units.modules = modules;
        kir_units.cpu_image = Some(Arc::clone(cpu));
        cpu.install_kir(table)
            .map_err(|message| vec![mir_diag(input, message)])?;
        CpuLaneEngine::shared().install(cpu);
        cpu_kir_units = Some(kir_units);
    }

    let refusals: Vec<(MirFunctionId, String)> = std::mem::take(&mut image.refused)
        .into_iter()
        .map(|(id, reason)| {
            let name = validated
                .program()
                .functions
                .iter()
                .find(|function| function.id == id)
                .and_then(|function| function.name)
                .map_or_else(
                    || id.0.to_string(),
                    |symbol| interner.resolve(symbol).to_owned(),
                );
            (
                id,
                format!("kernel `{name}` cannot run as a unit sequence: {reason}"),
            )
        })
        .collect();

    let mut refused_map: BTreeMap<MirFunctionId, String> = refusals.iter().cloned().collect();
    if let Some(units) = &cpu_kir_units {
        for (function, reason) in &units.refused {
            refused_map.insert(*function, reason.clone());
        }
        for (entry, printed) in &units.units {
            let mut records_for_entry = Vec::with_capacity(printed.classes.len());
            let mut missing = None;
            for (record, index) in &printed.classes {
                let present = record
                    .stages
                    .first()
                    .is_some_and(|stage| units.isolated.contains_key(&stage.entry))
                    || units.modules.get(*index).is_some();
                if present {
                    records_for_entry.push(record.clone());
                } else {
                    missing = Some(record.program.clone());
                    break;
                }
            }
            if let Some(program) = missing {
                refused_map.insert(
                    printed.function,
                    format!(
                        "kernel `{entry}` cannot launch through KIR: class `{program}` has no module"
                    ),
                );
                continue;
            }
            if let Err(error) = radix_kir::check_classes(&records_for_entry) {
                refused_map.insert(
                    printed.function,
                    format!("kernel `{entry}` cannot launch through KIR: {error}"),
                );
            }
        }
    }
    let kir_refusal_diags = kir_only_kernel_refusals(
        input,
        lowered,
        validated,
        interner,
        &refused_map,
        Some(entries),
    );
    if !kir_refusal_diags.is_empty() {
        return Err(kir_refusal_diags);
    }

    let units: Vec<radix_kir_lower::KernelUnit> =
        image.kernels.into_iter().map(|(_, unit)| unit).collect();
    let image_kernel_ids: Vec<MirFunctionId> = units.iter().map(|unit| unit.function).collect();

    let types = validated.validation().types.as_table();
    let mut records = HashMap::new();
    for resource in units.iter().flat_map(|unit| &unit.resources) {
        let ty = resource.version.element_ty.semantic_id();
        if matches!(types.get(ty), radix_types::Type::Struct(_))
            && !records.contains_key(&ty)
            && let Ok(layout) = RecordLayout::resolve(ty, validated.validation())
        {
            records.insert(ty, Arc::new(layout));
        }
    }

    let prelaunch_checks: Vec<(MirFunctionId, MirFunctionId)> = lowered
        .device_function_metadata
        .iter()
        .filter_map(|(function, row)| row.prelaunch.map(|prelaunch| (*function, prelaunch)))
        .collect();
    let mut claims: Vec<(MirFunctionId, MirFunctionId)> = lowered
        .device_function_metadata
        .iter()
        .filter_map(|(variant, row)| {
            (row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry)
                .then_some((row.identity.parent, *variant))
        })
        .collect();
    claims.extend(identity_kernel_claims(
        validated.program(),
        image_kernel_ids.iter().copied(),
        &claims,
    ));

    let kernel_set: BTreeSet<MirFunctionId> = image_kernel_ids.iter().copied().collect();
    let omission_map: BTreeMap<MirFunctionId, String> = omissions.iter().cloned().collect();
    let mut dispatch_targets: handroll::FxHashSet<MirFunctionId> =
        kernel_set.iter().copied().collect();
    for (source, variant) in &claims {
        if kernel_set.contains(variant)
            && !refused_map.contains_key(variant)
            && !omission_map.contains_key(source)
        {
            dispatch_targets.insert(*source);
        }
    }
    let mut declined: handroll::FxHashMap<MirFunctionId, String> =
        omission_map.iter().map(|(k, v)| (*k, v.clone())).collect();
    for (function, reason) in &refused_map {
        declined.entry(*function).or_insert_with(|| reason.clone());
    }
    let prelaunch_by_fn: BTreeMap<MirFunctionId, MirFunctionId> =
        prelaunch_checks.iter().copied().collect();
    let mut route_prelaunch: handroll::FxHashMap<MirFunctionId, MirFunctionId> =
        prelaunch_by_fn.iter().map(|(k, v)| (*k, *v)).collect();
    for (source, variant) in &claims {
        if let Some(prelaunch) = prelaunch_by_fn.get(variant).copied() {
            route_prelaunch.entry(*source).or_insert(prelaunch);
        }
    }
    let device_route = DeviceRoute {
        dispatch_targets,
        counted_functions: Default::default(),
        prelaunch_checks: route_prelaunch,
        declined,
    };

    let result_buffers = std::mem::take(&mut image.result_buffers)
        .into_iter()
        .map(|(function, row)| (function, row.into_iter().map(|id| id.0).collect()))
        .collect();
    let param_buffers = std::mem::take(&mut image.param_buffers)
        .into_iter()
        .map(|(function, row)| {
            (
                function,
                row.into_iter().map(|buf| buf.map(|id| id.0)).collect(),
            )
        })
        .collect();

    Ok(PreparedCpuDeviceImage {
        artifact: image.artifact,
        units,
        kir_owned: image.kir_owned,
        records,
        omissions,
        prelaunch_checks,
        refusals,
        result_buffers,
        mut_params: image.mut_params,
        param_buffers,
        extents: image.extents,
        empty_reductions: image.empty_reductions,
        result_layouts: image.result_layouts,
        virtual_point_results: image.virtual_point_results,
        return_shapes: image.return_shapes,
        write_maps: image.write_maps,
        group_full_writes: image.group_full_writes,
        read_maps: image.read_maps,
        identity_sums: image.identity_sums,
        cpu_kir_units,
        backward: image.backward,
        claims,
        fault_sites: image.fault_sites,
        genus_layouts: image.genus_layouts,
        resource_sources: image.resource_sources,
        semantics: image.semantics,
        prepared_regions: image.prepared_regions,
        caller_regions: image.caller_regions,
        interner: interner.clone(),
        device_route,
    })
}
