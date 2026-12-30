//! Per-target KIR program selection: the opened device's facts matched
//! against `radix-kir`'s target table (launch ownership, design unit 5).
//!
//! A row of the table is admitted when the device meets its requirements:
//! the device kind, a CUDA compute capability of at least 8.0 for
//! `nvptx-sm80`, the exact AMD `gfx` IP version for an `amdgcn` row (AMD
//! reports it in the compute-capability field: 9.4 for `gfx942`), and, when
//! the device reports them, the subgroup width the target's programs assume
//! and at least the shared memory the target allows a program. No admitted
//! row is a refusal by name, never a fallback to another target. Programs
//! printed for the admitted row are the ones a session launches.

use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use radix_kir::Target;
use std::fmt;

/// The opened device a KIR selection reads: its class and capabilities.
pub type KirDevice = (DeviceClass, DeviceCapabilities);

/// A KIR compiler refusal with its stable semantic class retained for dispatch.
#[derive(Clone, Debug)]
pub struct KirRefusal {
    pub reason: String,
    pub class: radix_kir_lower::RefusalClass,
}

impl KirRefusal {
    fn internal(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            class: radix_kir_lower::RefusalClass::Internal,
        }
    }
}

pub(super) fn printer_refusal(error: radix_kir::printer::PrintError) -> KirRefusal {
    use radix_kir::printer::PrintError;
    let class = match &error {
        PrintError::NotImplemented { class, .. } => *class,
        PrintError::Refused { .. } => radix_kir_lower::RefusalClass::Impossible,
        PrintError::Invalid(_) | PrintError::RoutineStage { .. } => {
            radix_kir_lower::RefusalClass::Internal
        }
    };
    KirRefusal {
        reason: error.to_string(),
        class,
    }
}

/// A device that meets `target`'s admission requirements and no more: the one
/// [`super::kir_target::kir_target_for`] maps back to `target`. `None` for a
/// target with no GPU device class (Cranelift images do not decide ownership
/// this way).
pub fn nominal_device(target: &Target) -> Option<KirDevice> {
    let (backend, major, minor) = match target.kind {
        radix_kir::TargetKind::Metal => {
            if target.supports(radix_kir::capability::Feature::Matmul2d) {
                (DeviceBackend::Metal, 4, 0)
            } else {
                (DeviceBackend::Metal, 0, 0)
            }
        }
        radix_kir::TargetKind::Nvptx => (DeviceBackend::Cuda, 8, 0),
        radix_kir::TargetKind::Amdgcn(radix_kir::target::AmdgcnArch::Gfx942) => {
            (DeviceBackend::Amd, 9, 4)
        }
        _ => return None,
    };
    Some((
        DeviceClass::Backend(backend),
        DeviceCapabilities {
            compute_capability: ComputeCapability { major, minor },
            sm_count: 0,
            dtype_surface: DtypeSurface::empty(),
            max_threads_per_workgroup: target.max_workgroup,
            workgroup_shared_memory_min_bytes: 0,
            // Unreported: the table checks only a device that reports them.
            workgroup_shared_memory_max_bytes: 0,
            collective_width: 0,
            unified_memory: false,
        },
    ))
}

/// Nominal CPU capabilities for static KIR inspection without opening a device.
pub fn nominal_cpu_device() -> KirDevice {
    (
        DeviceClass::Cpu,
        DeviceCapabilities {
            compute_capability: ComputeCapability { major: 0, minor: 0 },
            sm_count: 0,
            dtype_surface: DtypeSurface::empty(),
            max_threads_per_workgroup: 0,
            workgroup_shared_memory_min_bytes: 0,
            workgroup_shared_memory_max_bytes: 0,
            collective_width: 0,
            unified_memory: false,
        },
    )
}

/// Why no target row admits a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirTargetRefusal {
    pub device: &'static str,
    pub reason: String,
}

impl fmt::Display for KirTargetRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "no KIR target admits this {} device: {}",
            self.device, self.reason
        )
    }
}

/// The KIR target whose programs run on a device of `class` with
/// `capabilities`.
pub fn kir_target_for(
    class: DeviceClass,
    capabilities: &DeviceCapabilities,
) -> Result<Target, KirTargetRefusal> {
    let refuse = |device, reason: String| KirTargetRefusal { device, reason };
    let (device, candidates) = match class {
        DeviceClass::Cpu => ("cpu", vec![Target::cranelift()]),
        DeviceClass::Backend(DeviceBackend::Metal) => {
            ("metal", vec![Target::metal4(), Target::metal()])
        }
        DeviceClass::Backend(DeviceBackend::Cuda) => ("cuda", vec![Target::nvptx_sm80()]),
        DeviceClass::Backend(DeviceBackend::Amd) => ("amd", vec![Target::amdgcn_gfx942()]),
    };
    let mut reasons = Vec::new();
    for target in candidates {
        match admits(&target, class, capabilities) {
            Ok(()) => return Ok(target),
            Err(reason) => reasons.push(format!("{}: {reason}", target.id)),
        }
    }
    Err(refuse(device, reasons.join("; ")))
}

/// A valid KIR construct this crate has not implemented yet.
fn not_yet(feature: impl Into<String>) -> radix_kir::printer::PrintError {
    radix_kir::printer::PrintError::not_implemented(feature, "none")
}

/// Whether `target`'s requirements are met.
fn admits(
    target: &Target,
    class: DeviceClass,
    capabilities: &DeviceCapabilities,
) -> Result<(), String> {
    let cc = capabilities.compute_capability;
    match class {
        DeviceClass::Backend(DeviceBackend::Metal)
            if target.supports(radix_kir::capability::Feature::Matmul2d) && cc.major < 4 =>
        {
            return Err(format!(
                "Metal tensor-ops tier {}.{} is below 4.0",
                cc.major, cc.minor
            ));
        }
        DeviceClass::Backend(DeviceBackend::Cuda) if (cc.major, cc.minor) < (8, 0) => {
            return Err(format!(
                "compute capability {}.{} is below 8.0",
                cc.major, cc.minor
            ));
        }
        DeviceClass::Backend(DeviceBackend::Amd) => {
            let arch = (cc.major, cc.minor);
            let wanted = match target.kind {
                radix_kir::TargetKind::Amdgcn(radix_kir::target::AmdgcnArch::Gfx942) => (9, 4),
                _ => return Err(format!("no gfx version is known for `{}`", target.id)),
            };
            if arch != wanted {
                return Err(format!(
                    "gfx IP version {}.{} is not {}.{}",
                    arch.0, arch.1, wanted.0, wanted.1
                ));
            }
        }
        _ => {}
    }
    if class != DeviceClass::Cpu {
        let width = capabilities.collective_width;
        if width != 0 && width != target.subgroup_width {
            return Err(format!(
                "subgroup width {width} is not the target's {}",
                target.subgroup_width
            ));
        }
        let shared = u64::from(capabilities.workgroup_shared_memory_max_bytes);
        if shared != 0 && shared < target.shared_bytes {
            return Err(format!(
                "{shared} bytes of workgroup memory is below the target's {}",
                target.shared_bytes
            ));
        }
    }
    Ok(())
}

/// The opt-in direct AMDGCN producer at the materialization seam.
#[cfg(all(test, feature = "kir-amdgcn-direct"))]
#[path = "kir_amdgcn_direct_test.rs"]
mod kir_amdgcn_direct_test;
#[cfg(test)]
#[path = "kir_target_test.rs"]
mod kir_target_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "kir_scatter_add_test.rs"]
mod kir_scatter_add_test;

/// One row kernel whose launch KIR owns: its MIR function and, per class
/// in selection order, the dispatch record and the index of the module that
/// holds the class's kernels ([`KirRowUnits::modules`]).

#[derive(Clone)]
pub struct KirPrinted {
    pub function: radix_mir::MirFunctionId,
    pub classes: Vec<(radix_kir::DispatchRecord, usize)>,
}

/// The operands and extents of a fused attention call: queries
/// `[kv_heads, q_per_kv, rows, head_dim]`, keys and values `[kv_heads,
/// capacity, head_dim]`, an optional cursor of four words and an output of
/// `rows * kv_heads * q_per_kv * head_dim` elements. The bindings are MIR
/// binding numbers.
#[derive(Debug, Clone)]
pub struct AttentionShapes {
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub cursor: Option<u32>,
    pub out: u32,
    pub kv_heads: u64,
    pub q_per_kv: u64,
    pub head_dim: u64,
}

/// Where a CPU gather stage's fault keeps the row extent it names.
#[cfg(feature = "mir-clif")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KirGatherRows {
    /// The launch binding of the table's leading-axis extent.
    Binding { binding: usize, offset: usize },
    /// The literal extent the body compares against.
    Literal(u32),
}

/// A CPU gather stage's fault facts: where its ids and row extent live.
#[cfg(feature = "mir-clif")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KirGatherSite {
    pub ids: usize,
    pub rows: KirGatherRows,
    pub id_width: u32,
    pub id_signed: bool,
}

/// What KIR makes of a program's row kernels on the opened device.

#[derive(Default, Clone)]
pub struct KirRowUnits {
    /// Opt-in, successfully printed single-class Metal lane programs by unit entry.
    pub metal_candidates: std::collections::BTreeMap<String, std::sync::Arc<radix_kir::Program>>,
    /// Printed class programs by entry.
    pub units: std::collections::BTreeMap<String, KirPrinted>,
    /// The modules the class programs print: one Metal library holds every
    /// class of the program (its helpers and entry names are the module's);
    /// NVPTX and AMDGCN print one module per class.
    pub modules: Vec<radix_device_core::runtime::ModuleSource>,
    /// Each Metal class program alone as its own module, by its first stage
    /// entry: the module the dispatcher compiles when a call first selects the
    /// class, so one unselected class is never compiled and one kernel's
    /// failure refuses only that kernel.
    pub isolated: std::collections::BTreeMap<String, radix_device_core::runtime::ModuleSource>,
    /// Partial counts consumed by successfully printed reduction tails, by entry.
    pub reduction_tails: std::collections::BTreeMap<String, u64>,
    /// The launch operands needed to validate runtime RoPE scalars and extents.
    pub rope_operands: std::collections::BTreeMap<String, radix_kir_lower::recipes::RopeOperands>,
    /// The gather sites a CPU stage's fault names, by printed stage entry:
    /// the ids binding and the table's row extent.
    #[cfg(feature = "mir-clif")]
    pub gather_sites: std::collections::BTreeMap<String, KirGatherSite>,
    /// The shapes a fused attention kernel's call must have, by entry,
    /// checked before every launch.
    pub attention_shapes: std::collections::BTreeMap<String, AttentionShapes>,
    /// Row kernels KIR cannot launch on this device, by function, with the
    /// reason: the device has no KIR target, or lowering, printing, the
    /// record or materialization failed. Calling one fails by name; it never
    /// falls back to another emitter.
    pub refused: Vec<(radix_mir::MirFunctionId, String)>,
    /// The refusal class attached to lowering and printing failures, including
    /// lane kernels that keep their old body unless the image is KIR-only.
    pub refusal_classes:
        std::collections::BTreeMap<radix_mir::MirFunctionId, radix_kir_lower::RefusalClass>,
    /// Row kernels in a form KIR does not lower yet (a fused input), by
    /// entry, with the form: they keep their existing body until lane-kernel
    /// lowering moves them.
    pub not_yet: Vec<(String, String, super::session_dispatch::DeviceRefusalClass)>,
    /// The CPU image whose token the classes name: held by the dispatcher until
    /// the run ends, because a class module compiles after image construction
    /// returns and the CPU engine resolves a module through that image.
    #[cfg(feature = "mir-clif")]
    pub cpu_image: Option<std::sync::Arc<super::cpu_engine::CpuImage>>,
}

impl KirRowUnits {
    /// Count surviving KIR class programs prepared across all admitted entries.
    #[must_use]
    pub fn prepared_class_programs(&self) -> u64 {
        let count: usize = self
            .units
            .values()
            .map(|printed| printed.classes.len())
            .sum();
        u64::try_from(count).unwrap_or(u64::MAX)
    }
}

/// The modules being printed: Metal classes join one library, other targets
/// get a module per class.

#[derive(Default)]
pub struct ModuleSink {
    modules: Vec<radix_device_core::runtime::ModuleSource>,
    /// Lower, print and record every class program but materialize no module:
    /// the decision whether KIR launches a kernel, taken before any session
    /// exists ([`ModuleSink::dry`]).
    dry: bool,
    /// Buffered Metal class programs per compatible target group, each with its
    /// own index in `modules`.
    metal: Vec<MetalSink>,
    /// The CPU image's token and the native stages compiled so far: the Cranelift target compiles
    /// each stage to a chunk executor as it prints it, and every class of the session shares the
    /// image's one token.
    #[cfg(feature = "mir-clif")]
    cpu: Option<CpuStages>,
    /// Cumulative emitter timings and subprocess counts observed through this sink.
    metrics: crate::receipt::KirEmitterMetrics,
    /// Session-scoped verified capability bindings for CUDA and Metal emitters.
    emitter_session: crate::emitter_session::EmitterSession,
}

/// Buffered Metal class programs waiting for final combined-library emission.
#[allow(dead_code)]
struct MetalSink {
    target: Target,
    index: usize,
    entries: std::collections::BTreeSet<String>,
    items: Vec<(radix_kir::Program, Target)>,
    recorded_entries: Vec<Vec<String>>,
    recorded_dispatches: Vec<radix_kir::DispatchRecord>,
    isolated: std::collections::BTreeMap<String, radix_device_core::runtime::ModuleSource>,
    /// Validated combined module produced by an `emit_module` batch that covers
    /// every item currently in `items`; cleared whenever another item is pushed.
    finalized: Option<radix_device_core::runtime::ModuleSource>,
}

/// The native stages of a CPU session, by printed entry symbol, before their kernels are named.
#[cfg(feature = "mir-clif")]
struct CpuStages {
    token: Vec<u8>,
    stages: Vec<(String, super::native_clif::KirChunk)>,
}

impl ModuleSink {
    pub(super) const fn is_dry(&self) -> bool {
        self.dry
    }

    /// A sink that checks each class program prints and records, and keeps
    /// nothing: no module is compiled (an AMD code object is not built) and
    /// every class is paired with module index zero. It answers which
    /// kernels KIR launches on a target without a device or a toolchain.
    pub fn dry() -> Self {
        Self {
            dry: true,
            ..Self::default()
        }
    }

    /// A sink for the CPU device: every class program printed for the Cranelift target compiles
    /// to native stages kept for the image `token` names ([`ModuleSink::finish_cpu`]).
    #[cfg(feature = "mir-clif")]
    pub fn cpu(token: Vec<u8>) -> Self {
        Self {
            cpu: Some(CpuStages {
                token,
                stages: Vec::new(),
            }),
            ..Self::default()
        }
    }

    /// Return cumulative emitter metrics observed by this sink so far.
    #[must_use]
    pub const fn metrics(&self) -> &crate::receipt::KirEmitterMetrics {
        &self.metrics
    }

    /// Return the number of existing Metal items buffered for `target` in this
    /// non-dry sink. Incompatible Metal targets live in separate `MetalSink`
    /// entries so they never mix in one `emit_module` batch.
    #[cfg(feature = "mir-metal")]
    pub(super) fn metal_batch_prior_len(&self, target: &Target) -> Option<usize> {
        if self.dry {
            return None;
        }
        Some(
            self.metal
                .iter()
                .find(|metal| metal.target == *target)
                .map_or(0, |metal| metal.items.len()),
        )
    }

    /// Emit `items` together with any compatible earlier items buffered for
    /// `target` through a single `emit_module` call, validating complete
    /// dispatch equality for prior items and committing the combined and
    /// isolated libraries atomically.
    #[cfg(feature = "mir-metal")]
    pub(super) fn emit_metal_module_batch(
        &mut self,
        target: &Target,
        items: &[(radix_kir::Program, Target)],
    ) -> Result<(usize, Vec<radix_kir::DispatchRecord>), radix_kir::printer::PrintError> {
        let prior_len = self.metal_batch_prior_len(target).ok_or_else(|| {
            radix_kir::printer::PrintError::internal(
                "Metal module batch cannot run on a dry sink",
                "metal",
            )
        })?;
        let mut batch_items = Vec::with_capacity(prior_len + items.len());
        if let Some(metal) = self.metal.iter().find(|metal| metal.target == *target) {
            batch_items.extend(metal.items.iter().cloned());
        }
        batch_items.extend(items.iter().cloned());
        let emitted = crate::device_kernels_metal::emit_module_with_session(
            &batch_items,
            &mut self.metrics,
            &mut self.emitter_session,
        )?;
        self.commit_metal_module_batch(target, prior_len, items, emitted)
            .map_err(|error| radix_kir::printer::PrintError::internal(error, "metal"))
    }

    #[cfg(feature = "mir-metal")]
    fn commit_metal_module_batch(
        &mut self,
        target: &Target,
        prior_len: usize,
        items: &[(radix_kir::Program, Target)],
        emitted: crate::device_kernels_metal::EmittedMetalModule,
    ) -> Result<(usize, Vec<radix_kir::DispatchRecord>), String> {
        use radix_device_core::runtime::ModuleSource;
        let expected_len = prior_len + items.len();
        if emitted.programs.len() != expected_len {
            return Err(format!(
                "Metal batched library returned {} programs, expected {expected_len}",
                emitted.programs.len()
            ));
        }
        if let Some(metal) = self.metal.iter().find(|metal| metal.target == *target) {
            verify_metal_prior_items(
                &metal.recorded_entries,
                &metal.recorded_dispatches,
                &emitted.programs[..prior_len],
            )?;
        }
        let isolated = build_metal_isolated_map(&emitted.programs)?;
        let combined = ModuleSource::new(emitted.msl.into_bytes(), emitted.entries);
        let mut lane_entries = Vec::with_capacity(items.len());
        let mut lane_dispatches = Vec::with_capacity(items.len());
        for program in &emitted.programs[prior_len..] {
            lane_entries.push(program.entries.clone());
            lane_dispatches.push(program.dispatch.clone());
        }
        let metal = if let Some(pos) = self.metal.iter().position(|metal| metal.target == *target) {
            &mut self.metal[pos]
        } else {
            let index = self.modules.len();
            self.modules.push(ModuleSource::new(Vec::new(), Vec::new()));
            self.metal.push(MetalSink {
                target: target.clone(),
                index,
                entries: std::collections::BTreeSet::new(),
                items: Vec::new(),
                recorded_entries: Vec::new(),
                recorded_dispatches: Vec::new(),
                isolated: std::collections::BTreeMap::new(),
                finalized: None,
            });
            let pos = self.metal.len() - 1;
            &mut self.metal[pos]
        };
        for entries in &lane_entries {
            for entry in entries {
                metal.entries.insert(entry.clone());
            }
        }
        metal.items.extend(items.iter().cloned());
        metal.recorded_entries.extend(lane_entries);
        metal
            .recorded_dispatches
            .extend(lane_dispatches.iter().cloned());
        metal.isolated = isolated;
        metal.finalized = Some(combined);
        Ok((metal.index, lane_dispatches))
    }

    /// Emit a validated batch of compatible CUDA programs through `emit --json`,
    /// keeping each program's PTX as its own lazily loadable module (or index 0
    /// when `dry`). Nothing is pushed into `self.modules` unless the whole batch
    /// validates cleanly.
    #[cfg(feature = "device")]
    pub(super) fn emit_cuda_batch(
        &mut self,
        items: &[(radix_kir::Program, Target)],
        limits: crate::device_kernels_cuda::BatchLimits,
    ) -> Result<Vec<(radix_kir::DispatchRecord, usize)>, crate::device_kernels_cuda::BatchError>
    {
        let emitted = crate::device_kernels_cuda::print_batch_with_session(
            items,
            limits,
            &mut self.metrics,
            &mut self.emitter_session,
        )?;
        let mut pending = Vec::with_capacity(emitted.len());
        let mut records = Vec::with_capacity(emitted.len());
        for (record, printed) in emitted {
            if self.dry {
                records.push((record, 0));
                continue;
            }
            let radix_kir::printer::Artifact::Text(text) = printed.artifact else {
                return Err(crate::device_kernels_cuda::BatchError::InvalidResponse(
                    "CUDA emitter did not return PTX text".into(),
                ));
            };
            let entries = printed
                .stages
                .into_iter()
                .map(|stage| stage.entry)
                .collect();
            pending.push(radix_device_core::runtime::ModuleSource::new(
                text.into_bytes(),
                entries,
            ));
            records.push((record, 0));
        }
        if !self.dry {
            let base = self.modules.len();
            self.modules.extend(pending);
            for (offset, (_, index)) in records.iter_mut().enumerate() {
                *index = base + offset;
            }
        }
        Ok(records)
    }

    /// The CPU session's modules (one per class, all under the image's token) and its native
    /// stages, each named for the logical kernel it serves: `units` says which kernel owns which
    /// stage entry.
    ///
    /// # Errors
    /// A sink that is not a CPU sink, a stage no kernel of `units` owns, or a stage entry two
    /// stages share.
    #[cfg(feature = "mir-clif")]
    pub fn finish_cpu(
        self,
        units: &std::collections::BTreeMap<String, KirPrinted>,
        gather_sites: &std::collections::BTreeMap<String, KirGatherSite>,
    ) -> Result<
        (
            Vec<radix_device_core::runtime::ModuleSource>,
            super::native_clif::KirTable,
        ),
        String,
    > {
        let (modules, table, _) = self.finish_cpu_with_metrics(units, gather_sites)?;
        Ok((modules, table))
    }

    /// Like [`ModuleSink::finish_cpu`], also returning accumulated emitter metrics.
    ///
    /// # Errors
    /// A sink that is not a CPU sink, a stage no kernel of `units` owns, or a stage entry two
    /// stages share.
    #[cfg(feature = "mir-clif")]
    pub fn finish_cpu_with_metrics(
        self,
        units: &std::collections::BTreeMap<String, KirPrinted>,
        gather_sites: &std::collections::BTreeMap<String, KirGatherSite>,
    ) -> Result<
        (
            Vec<radix_device_core::runtime::ModuleSource>,
            super::native_clif::KirTable,
            crate::receipt::KirEmitterMetrics,
        ),
        String,
    > {
        let cpu = self.cpu.ok_or("the module sink is not a CPU sink")?;
        let mut owners: std::collections::BTreeMap<&str, &str> = std::collections::BTreeMap::new();
        for (kernel, printed) in units {
            for (record, _) in &printed.classes {
                for stage in &record.stages {
                    owners.insert(stage.entry.as_str(), kernel.as_str());
                }
            }
        }
        let mut table = super::native_clif::KirTable::default();
        for (entry, mut chunk) in cpu.stages {
            // A stage of a kernel that did not survive (refused after printing) has no owner and
            // is dropped with it.
            let Some(kernel) = owners.get(entry.as_str()) else {
                continue;
            };
            chunk.set_kernel(kernel);
            if let Some(site) = gather_sites.get(&entry) {
                chunk.set_gather_site(*site);
            }
            if table
                .stages
                .insert(entry.clone(), std::sync::Arc::new(chunk))
                .is_some()
            {
                return Err(format!("the stage entry `{entry}` is held by two stages"));
            }
        }
        table.served = units.keys().cloned().collect();
        Ok((self.modules, table, self.metrics))
    }

    /// Print one class program for the CPU: compile its stages to native chunk executors and
    /// give the class a module under the image's token.
    #[cfg(feature = "mir-clif")]
    fn print_cpu(
        &mut self,
        program: &radix_kir::Program,
        target: &Target,
        printed: &radix_kir::Printed,
    ) -> Result<(radix_kir::DispatchRecord, usize), String> {
        let cpu = self
            .cpu
            .as_mut()
            .ok_or("a Cranelift class program has no CPU image to compile for")?;
        let (record, chunks) =
            super::cpu_kir::print_cpu_class_from_printed(program, target, printed)?;
        let entries = record
            .stages
            .iter()
            .map(|stage| stage.entry.clone())
            .collect();
        // The image's table is keyed by printed entry: a class that repeats another's is refused.
        for (entry, _) in &chunks {
            if cpu.stages.iter().any(|(held, _)| held == entry) {
                return Err(format!(
                    "its stage entry `{entry}` is already taken by another stage"
                ));
            }
        }
        cpu.stages.extend(chunks);
        self.modules
            .push(radix_device_core::runtime::ModuleSource::new(
                cpu.token.clone(),
                entries,
            ));
        Ok((record, self.modules.len() - 1))
    }

    /// The modules, the Metal library's text filled in, and each Metal class
    /// program alone as its own module, by the class's first stage entry: what
    /// the dispatcher compiles at the class's first selection.
    ///
    /// # Errors
    /// The Metal plugin fails to emit the batched library or disagrees with
    /// the stage entries recorded while building the sink.
    pub fn finish(
        self,
    ) -> Result<
        (
            Vec<radix_device_core::runtime::ModuleSource>,
            std::collections::BTreeMap<String, radix_device_core::runtime::ModuleSource>,
        ),
        String,
    > {
        let (modules, isolated, _) = self.finish_with_metrics()?;
        Ok((modules, isolated))
    }

    /// Like [`ModuleSink::finish`], also returning accumulated emitter metrics.
    ///
    /// # Errors
    /// The Metal plugin fails to emit the batched library or disagrees with
    /// the stage entries recorded while building the sink.
    pub fn finish_with_metrics(
        mut self,
    ) -> Result<
        (
            Vec<radix_device_core::runtime::ModuleSource>,
            std::collections::BTreeMap<String, radix_device_core::runtime::ModuleSource>,
            crate::receipt::KirEmitterMetrics,
        ),
        String,
    > {
        let mut modules = self.modules;
        let mut isolated = std::collections::BTreeMap::new();
        for metal in self.metal {
            let group_isolated = if let Some(finalized) = metal.finalized {
                modules[metal.index] = finalized;
                metal.isolated
            } else if metal.items.len() == 1 {
                if let Some(single) = metal.isolated.values().next() {
                    modules[metal.index] = single.clone();
                }
                metal.isolated
            } else if !metal.items.is_empty() {
                let emitted = crate::device_kernels_metal::emit_module_with_session(
                    &metal.items,
                    &mut self.metrics,
                    &mut self.emitter_session,
                )
                .map_err(|error| error.to_string())?;
                verify_metal_prior_items(
                    &metal.recorded_entries,
                    &metal.recorded_dispatches,
                    &emitted.programs,
                )?;
                let built = build_metal_isolated_map(&emitted.programs)?;
                modules[metal.index] = radix_device_core::runtime::ModuleSource::new(
                    emitted.msl.into_bytes(),
                    emitted.entries,
                );
                built
            } else {
                continue;
            };
            for (entry, source) in group_isolated {
                if isolated.insert(entry.clone(), source).is_some() {
                    return Err(format!(
                        "Metal isolated library entry `{entry}` collides across incompatible target groups"
                    ));
                }
            }
        }
        Ok((modules, isolated, self.metrics))
    }
}

/// The printed KIR class programs of every row kernel (row softmax, causal
/// softmax, RMS norm, layer norm) for the opened device. Their modules go to
/// `sink`, which the GEMV and scan kernels of the same session share, so all
/// the session's Metal kernels are one library; the caller sets
/// [`KirRowUnits::modules`] from [`ModuleSink::finish`].
///
/// The target is selected when the first row kernel lowers, so a program
/// whose row kernels are all in forms KIR does not lower yet never asks the
/// device for a target. A row kernel KIR cannot launch is refused by name in
/// [`KirRowUnits::refused`]; the session still opens and its other kernels
/// run.
///
/// # Errors
/// A row kernel with no emitted body: the image and its emissions disagree.

#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_row_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    functions: &[radix_mir::MirFunction],
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::LowerError;
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        if !matches!(
            unit.plan,
            CollectionKernelPlan::RowSoftmax(_)
                | CollectionKernelPlan::CausalMaskedSoftmax(_)
                | CollectionKernelPlan::RmsNormalization(_)
                | CollectionKernelPlan::LayerNormalization(_)
        ) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let prelaunch = metadata
            .get(&unit.function)
            .and_then(|row| row.prelaunch)
            .and_then(|id| functions.iter().find(|function| function.id == id));
        let operands = match radix_kir_lower::recipes::row_operands_with_prelaunch(
            emission, &unit.plan, prelaunch,
        ) {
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
        let target = match target
            .get_or_insert_with(|| kir_target_for(device.0, &device.1).map_err(|r| r.to_string()))
        {
            Ok(target) => target,
            Err(reason) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    reason,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = resource_elems(unit, unit_types);
        match print_row_unit(
            unit,
            &operands,
            &elems,
            target,
            tier,
            determinism,
            gpu_library,
            sink,
        ) {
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

/// Print class programs for every per-row RoPE kernel into the shared module sink.

#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_rope_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::LowerError;
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        if !matches!(unit.plan, CollectionKernelPlan::Rope(_)) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let operands = match radix_kir_lower::recipes::rope_operands(emission, &unit.plan) {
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
        let target = match target
            .get_or_insert_with(|| kir_target_for(device.0, &device.1).map_err(|r| r.to_string()))
        {
            Ok(target) => target,
            Err(reason) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    reason,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = resource_elems(unit, unit_types);
        let programs = match radix_kir_lower::recipes::lower_rope_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &elems,
            target,
            tier,
            determinism,
        ) {
            Ok(programs) => programs,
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
        match print_programs_classified(&programs, target, sink, gpu_library) {
            Ok(classes) => {
                out.rope_operands.insert(unit.entry.clone(), operands);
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

/// Print isolated cross-entropy and log-sum-exp programs for the opened device.

#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_crux_entropia_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::LowerError;
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        if !matches!(
            unit.plan,
            CollectionKernelPlan::CruxEntropia(_)
                | CollectionKernelPlan::IntegerCrossEntropy(_)
                | CollectionKernelPlan::LogSumExp(_)
                | CollectionKernelPlan::Topk(_)
        ) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let target = match target.get_or_insert_with(|| {
            kir_target_for(device.0, &device.1).map_err(|reason| reason.to_string())
        }) {
            Ok(target) => target,
            Err(reason) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    reason,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = resource_elems(unit, unit_types);
        let lowered = match &unit.plan {
            CollectionKernelPlan::IntegerCrossEntropy(plan) => {
                radix_kir_lower::integer_cross_entropy_recipe::lower_kernel(
                    &unit.entry,
                    emission,
                    plan,
                    &elems,
                    target,
                    tier,
                    determinism,
                )
            }
            CollectionKernelPlan::LogSumExp(plan) => {
                radix_kir_lower::logsumexp_recipe::lower_kernel(
                    &unit.entry,
                    emission,
                    plan,
                    &elems,
                    target,
                    tier,
                    determinism,
                )
            }
            CollectionKernelPlan::Topk(plan) => {
                match radix_kir_lower::tensor_topk_recipe::lower_kernel(
                    &unit.entry,
                    emission,
                    plan,
                    &elems,
                    target,
                    tier,
                    determinism,
                ) {
                    Ok(Some(program)) => Ok(program),
                    Ok(None) => continue,
                    Err(err) => Err(err),
                }
            }
            _ => radix_kir_lower::recipes::lower_crux_kernel(
                &unit.entry,
                emission,
                &unit.plan,
                &elems,
                target,
                tier,
                determinism,
            ),
        };
        let program = match lowered {
            Ok(program) => program,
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
        match print_programs_classified(&[program], target, sink, gpu_library) {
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

/// Print class programs for every table-row gather kernel into the shared module sink.

#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_gather_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::LowerError;
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        let CollectionKernelPlan::Gather(plan) = &unit.plan else {
            continue;
        };
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let operands = match radix_kir_lower::recipes::gather_operands(emission, &unit.plan) {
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
        let target = match target
            .get_or_insert_with(|| kir_target_for(device.0, &device.1).map_err(|r| r.to_string()))
        {
            Ok(target) => target,
            Err(reason) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    reason,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = resource_elems(unit, unit_types);
        let programs = match radix_kir_lower::recipes::lower_gather_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &elems,
            target,
            tier,
            determinism,
        ) {
            Ok(programs) => programs,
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
        match print_programs_classified(&programs, target, sink, gpu_library) {
            Ok(classes) => {
                #[cfg(feature = "mir-clif")]
                if let Some(site) = gather_site(plan, &operands, &elems, &classes) {
                    for (record, _) in &classes {
                        for stage in &record.stages {
                            out.gather_sites.insert(stage.entry.clone(), site);
                        }
                    }
                }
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

/// The gather site a CPU stage's fault names: its ids binding and either the
/// launch binding of the table's leading-axis extent or the literal extent the
/// body compares against.
#[cfg(feature = "mir-clif")]
fn gather_site(
    plan: &radix_kir_lower::kernel_plan::GatherPlan,
    operands: &radix_kir_lower::recipes::GatherOperands,
    elems: &std::collections::BTreeMap<u32, radix_kir::ScalarType>,
    classes: &[(radix_kir::DispatchRecord, usize)],
) -> Option<KirGatherSite> {
    use radix_kir::param::BoundParam;
    use radix_kir::printer::BindingSource;
    let ids_name = radix_kir_lower::recipes::buffer_name(operands.ids);
    let table_name = radix_kir_lower::recipes::buffer_name(operands.table);
    let mut stages = classes.iter().flat_map(|(record, _)| &record.stages);
    let stage = stages.next()?;
    if stages.next().is_some() {
        return None;
    }
    let mut ids = None;
    let mut rows = match plan.table_rows {
        radix_kir_lower::kernel_plan::PlanDim::Literal(rows) => {
            Some(KirGatherRows::Literal(u32::try_from(rows).ok()?))
        }
        radix_kir_lower::kernel_plan::PlanDim::Runtime => None,
    };
    for (slot, binding) in stage.bindings.iter().enumerate() {
        match binding.param() {
            Some(BoundParam::Buffer { name, .. }) if name == &ids_name => ids = Some(slot),
            _ => {}
        }
        // The table's rows extent rides the stage's constants block, not a
        // per-parameter binding.
        if let BindingSource::Constants(block) = &binding.source {
            for entry in &block.entries {
                if let radix_kir::ConstantValue::Extent { buffer, axis: 0 } = &entry.value
                    && buffer == &table_name
                {
                    rows = Some(KirGatherRows::Binding {
                        binding: slot,
                        offset: usize::try_from(entry.offset).ok()?,
                    });
                }
            }
        }
    }
    Some(KirGatherSite {
        ids: ids?,
        rows: rows?,
        id_width: 4,
        id_signed: matches!(elems.get(&operands.ids), Some(radix_kir::ScalarType::I32)),
    })
}

/// Print class programs for every table-row scatter-add kernel into the shared module sink.

#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_scatter_add_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::LowerError;
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let target = match target
            .get_or_insert_with(|| kir_target_for(device.0, &device.1).map_err(|r| r.to_string()))
        {
            Ok(target) => target,
            Err(reason) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    reason,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = resource_elems(unit, unit_types);
        let lower = || match &unit.plan {
            CollectionKernelPlan::ScatterAdd(plan) => {
                let operands = radix_kir_lower::recipes::scatter_add_operands(emission, plan)?;
                let programs = radix_kir_lower::recipes::lower_scatter_add_kernel(
                    &unit.entry,
                    plan,
                    &operands,
                    &elems,
                    target,
                    tier,
                    determinism,
                )?;
                let output = radix_kir_lower::recipes::buffer_name(operands.output);
                let extent = match plan.result_rows {
                    radix_kir_lower::kernel_plan::PlanDim::Literal(rows) => {
                        radix_kir::Size::lit(rows)
                    }
                    radix_kir_lower::kernel_plan::PlanDim::Runtime => {
                        radix_kir::Size::extent(&output, 0)
                    }
                };
                Ok((
                    programs,
                    extent,
                    operands.ids,
                    plan.ids_layout == radix_mir::MirScalarLayout::I32,
                ))
            }
            CollectionKernelPlan::Indexed(plan) => {
                let programs = radix_kir_lower::indexed::lower_kernel(
                    &unit.entry,
                    plan,
                    emission,
                    &elems,
                    target,
                    tier,
                    determinism,
                )?;
                let extent =
                    radix_kir_lower::indexed::bounds_extent(plan).ok_or(LowerError::Shape {
                        reason: "invalid indexed axis",
                        class: radix_kir_lower::RefusalClass::Impossible,
                    })?;
                Ok((programs, extent, 1, plan.ids == radix_kir::ScalarType::I32))
            }
            _ => Err(LowerError::NotYet {
                recipe: "a non-indexed recipe in indexed lowering",
            }),
        };
        let (programs, _extent, _ids_binding, _signed) = match lower() {
            Ok(programs) => programs,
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
        match print_programs_classified(&programs, target, sink, gpu_library) {
            Ok(classes) => {
                #[cfg(feature = "mir-clif")]
                if let Some(site) = indexed_bounds_site(&_extent, _ids_binding, _signed, &classes) {
                    // Only the ID-bounds validation stage owns the fault; the
                    // accumulation stage reads the same ids but never faults.
                    if let Some((record, _)) = classes.first()
                        && let Some(stage) = record.stages.first()
                    {
                        out.gather_sites.insert(stage.entry.clone(), site);
                    }
                }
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

/// The scatter-add validation stage's bounds-fault facts: its ids binding and
/// either the launch binding of the output's leading-axis extent or the
/// literal row extent the body compares against. The stage launched first is
/// the ID-bounds validation stage.
#[cfg(feature = "mir-clif")]
fn indexed_bounds_site(
    extent: &radix_kir::Size,
    ids_binding: u32,
    signed: bool,
    classes: &[(radix_kir::DispatchRecord, usize)],
) -> Option<KirGatherSite> {
    use radix_kir::param::BoundParam;
    use radix_kir::printer::BindingSource;
    let ids_name = radix_kir_lower::recipes::buffer_name(ids_binding);
    let stage = classes
        .first()
        .and_then(|(record, _)| record.stages.first())?;
    let mut ids = None;
    let mut rows = match extent {
        radix_kir::Size::Literal(rows) => Some(KirGatherRows::Literal(u32::try_from(*rows).ok()?)),
        _ => None,
    };
    for (slot, binding) in stage.bindings.iter().enumerate() {
        if let Some(BoundParam::Buffer { name, .. }) = binding.param()
            && name == &ids_name
        {
            ids = Some(slot);
        }
        // The output's rows extent rides the stage's constants block, not a
        // per-parameter binding.
        if let BindingSource::Constants(block) = &binding.source {
            for entry in &block.entries {
                if let radix_kir::ConstantValue::Extent { buffer, axis } = &entry.value
                    && let radix_kir::Size::Extent {
                        buffer: expected,
                        axis: expected_axis,
                    } = extent
                    && buffer == expected
                    && axis == expected_axis
                {
                    rows = Some(KirGatherRows::Binding {
                        binding: slot,
                        offset: usize::try_from(entry.offset).ok()?,
                    });
                }
            }
        }
    }
    Some(KirGatherSite {
        ids: ids?,
        rows: rows?,
        id_width: 4,
        id_signed: signed,
    })
}

/// The static span of a row kernel whose launch KIR owns, read from what its
/// class programs state: every stage of every class splits (the kernel
/// splits), every stage replicates, or the first stage that names none gives
/// the reason. `None` when KIR does not launch this kernel (not a row plan,
/// a fused form, a type it does not take, or a lowering it refuses): the
/// planner's recipe rules apply to it, as they do to the dispatcher's
/// non-KIR path.
///
/// A split is target independent, so the programs are lowered for one fixed
/// target and never printed; static advice needs no device.
pub(super) fn row_static_span(
    unit: &radix_kir_lower::KernelUnit,
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    tier: radix_kir::KernelTier,
) -> Option<super::span_plan::StaticSpan> {
    let emission = emissions.get(&unit.entry)?;
    let restored = restore_emission_types(&unit.entry, emission).ok()?;
    let unit_types = restored.as_ref().unwrap_or(types);
    let elems = resource_elems(unit, unit_types);
    let target = Target::metal();
    let determinism = radix_kir::Determinism::Bounded;
    let classes = if matches!(unit.plan, radix_kir_lower::CollectionKernelPlan::Rope(_)) {
        let operands = radix_kir_lower::recipes::rope_operands(emission, &unit.plan).ok()?;
        radix_kir_lower::recipes::lower_rope_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &elems,
            &target,
            tier,
            determinism,
        )
    } else {
        let operands = radix_kir_lower::recipes::row_operands(emission, &unit.plan).ok()?;
        radix_kir_lower::recipes::lower_row_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &elems,
            &target,
            tier,
            determinism,
        )
    }
    .ok()?;
    Some(static_span_of_stages(
        classes
            .iter()
            .flat_map(|class| &class.stages)
            .map(|stage| &stage.span),
    ))
}

/// The static span the stage spans of a kernel's class programs state: every stage splits (the
/// kernel splits), every stage splits or replicates (it replicates where it must), or the first
/// stage that names no split gives the reason it runs on the first partition. Empty stage
/// evidence states no split, so it takes the conservative first-partition fallback.
pub(super) fn static_span_of_stages<'a>(
    spans: impl IntoIterator<Item = &'a radix_kir::StageSpan>,
) -> super::span_plan::StaticSpan {
    use super::span_plan::StaticSpan;
    use radix_kir::StageSpan;
    let mut replicates = false;
    let mut seen = false;
    for span in spans {
        seen = true;
        match span {
            StageSpan::SplitLanes { .. }
            | StageSpan::SplitWorkgroups { .. }
            | StageSpan::SplitWorkgroupsTiled { .. } => {}
            StageSpan::Replicate => replicates = true,
            StageSpan::First { reason } => {
                return StaticSpan::First(super::session_dispatch::span_fallback(*reason));
            }
        }
    }
    if replicates {
        StaticSpan::Replicates
    } else if seen {
        StaticSpan::Splits
    } else {
        StaticSpan::First(super::session_dispatch::span_fallback(
            radix_kir::SpanReason::Unstated,
        ))
    }
}

pub use radix_kir_lower::profile_resources::{lane_resource_elems, resource_elems};

/// Restore a decomposed kernel emission's subchain type table, when present.
pub(super) fn restore_emission_types(
    entry: &str,
    emission: &radix_kir_lower::KernelEmission,
) -> Result<Option<radix::module::semantic::TypeTable>, String> {
    emission
        .types
        .clone()
        .map(radix::module::semantic::TypeTable::from_snapshot)
        .transpose()
        .map_err(|error| format!("kernel `{entry}` type table: {error}"))
}

/// The refusal reason of a row kernel KIR cannot launch.

pub(super) fn refusal(entry: &str, reason: &dyn fmt::Display) -> String {
    format!("kernel `{entry}` cannot launch through KIR: {reason}")
}

pub(super) fn record_refusal(
    out: &mut KirRowUnits,
    function: radix_mir::MirFunctionId,
    entry: &str,
    reason: &dyn fmt::Display,
    class: radix_kir_lower::RefusalClass,
) {
    out.refused.push((function, refusal(entry, reason)));
    record_refusal_class(out, function, class);
}

pub(super) fn record_refusal_class(
    out: &mut KirRowUnits,
    function: radix_mir::MirFunctionId,
    class: radix_kir_lower::RefusalClass,
) {
    out.refusal_classes
        .entry(function)
        .and_modify(|existing| {
            if class == radix_kir_lower::RefusalClass::Internal {
                *existing = class;
            }
        })
        .or_insert(class);
}

/// Print one class program for `target` and make its dispatch record. Each
/// printer arm is built with its printer's feature; a target whose printer is
/// not built is refused by name.

#[allow(dead_code)]
pub fn print_class(
    program: &radix_kir::Program,
    target: &Target,
) -> Result<(radix_kir::DispatchRecord, radix_kir::Printed), String> {
    let printed = print_for(program, target).map_err(|error| error.to_string())?;
    let record =
        radix_kir::DispatchRecord::new(program, &printed).map_err(|error| error.to_string())?;
    Ok((record, printed))
}

/// Print `program` with the printer built for `target`. AMDGCN has two
/// producers and one is selected per binary: the direct gfx942 HSACO printer
/// when `kir-amdgcn-direct` is built, else the LLVM IR text printer of
/// `kir-amdgcn`. The direct producer is an explicit opt-in: its refusal of a
/// class or construct is returned as is, never answered by the LLVM text
/// printer or an external toolchain.

fn print_for(
    program: &radix_kir::Program,
    target: &Target,
) -> Result<radix_kir::Printed, radix_kir::printer::PrintError> {
    let mut metrics = crate::receipt::KirEmitterMetrics::default();
    print_for_with_metrics(program, target, &mut metrics, None)
}

fn print_for_with_metrics(
    program: &radix_kir::Program,
    target: &Target,
    metrics: &mut crate::receipt::KirEmitterMetrics,
    session: Option<&mut crate::emitter_session::EmitterSession>,
) -> Result<radix_kir::Printed, radix_kir::printer::PrintError> {
    match target.kind {
        #[cfg(feature = "mir-metal")]
        radix_kir::TargetKind::Metal => match session {
            Some(session) => crate::device_kernels_metal::print_with_taken_session(
                program,
                target,
                &[],
                metrics,
                session,
            ),
            None => crate::device_kernels_metal::print_with_metrics(program, target, metrics),
        },
        #[cfg(feature = "device")]
        radix_kir::TargetKind::Nvptx => match session {
            Some(session) => {
                crate::device_kernels_cuda::print_with_session(program, target, metrics, session)
            }
            None => crate::device_kernels_cuda::print_with_metrics(program, target, metrics),
        }
        .map_err(|message| radix_kir::PrintError::not_yet(message, "ptx")),
        #[cfg(feature = "kir-amdgcn-direct")]
        radix_kir::TargetKind::Amdgcn(_) => {
            crate::device_kernels_amd::print_direct_with_metrics(program, target, metrics)
        }
        #[cfg(all(feature = "kir-amdgcn", not(feature = "kir-amdgcn-direct")))]
        radix_kir::TargetKind::Amdgcn(_) => {
            crate::device_kernels_amd::print_llvm_with_metrics(program, target, metrics)
        }
        #[cfg(feature = "mir-clif")]
        radix_kir::TargetKind::Cranelift => {
            radix_kir::printer::Printer::print(&radix_kir_clif::kir::ClifPrinter, program, target)
        }
        _ => Err(not_yet(format!("a KIR printer for `{}`", target.id))),
    }
}

/// One target's class list of a kernel for the device section's wire form: every class program
/// printed and checked. `None` when the target's capability check refuses a program (a type it
/// lacks, such as `f64` on Metal): the kernel then has no list for that target and is refused by
/// name at the call, as in the launch path, and the other targets are unaffected. Any other
/// printing or record failure is a defect.
///
/// # Errors
/// A printer or record failure that is not a capability refusal, or a class list that is not a
/// checked list.

pub(super) fn wire_class_list(
    programs: &[radix_kir::Program],
    target: &Target,
    entry: &str,
) -> Result<Option<radix_mir_fmir::schema::WireKirClasses>, String> {
    let defect = |error: String| format!("kernel `{entry}` on `{}`: {error}", target.id);
    let mut records = Vec::with_capacity(programs.len());
    for program in programs {
        let printed = match print_for(program, target) {
            Ok(printed) => printed,
            Err(radix_kir::printer::PrintError::Refused { .. }) => return Ok(None),
            // The direct producer serves a subset by design, and the launch path records
            // each of its refusals by name at the call: its `NotImplemented` leaves the
            // kernel with no list on that target, as a capability refusal does.
            #[cfg(feature = "kir-amdgcn-direct")]
            Err(radix_kir::printer::PrintError::NotImplemented { .. })
                if matches!(target.kind, radix_kir::TargetKind::Amdgcn(_)) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(defect(error.to_string())),
        };
        records.push(
            radix_kir::DispatchRecord::new(program, &printed)
                .map_err(|error| defect(error.to_string()))?,
        );
    }
    radix_kir::check_classes(&records).map_err(|error| defect(error.to_string()))?;
    Ok(Some(radix_mir_fmir::schema::WireKirClasses {
        classes: records,
    }))
}

/// Whether a printer for `target` is built into this binary.

pub(super) fn printer_built(target: &Target) -> bool {
    match target.kind {
        radix_kir::TargetKind::Metal => {
            cfg!(feature = "mir-metal") && crate::device_kernels_metal::installed()
        }
        #[cfg(feature = "device")]
        radix_kir::TargetKind::Nvptx => crate::device_kernels_cuda::installed(),
        #[cfg(any(feature = "kir-amdgcn", feature = "kir-amdgcn-direct"))]
        radix_kir::TargetKind::Amdgcn(_) => crate::device_kernels_amd::installed(),
        radix_kir::TargetKind::Cranelift => cfg!(feature = "mir-clif"),
        _ => false,
    }
}

/// The class records of every row kernel KIR can launch, for every target
/// whose printer is built, as the device section carries them: per kernel,
/// one ordered class list per target in target-name order. A kernel KIR does
/// not lower (not a row plan, a fused form, a lowering it refuses) has no
/// entry; a target whose printer is not built
/// has no list. Records are determinism independent: the stated launches,
/// bindings and splits are the same either way.
///
/// # Errors
/// A printer or record failure, or a class list that is not a checked list
/// (a builder or printer defect).

pub fn row_wire_records(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
) -> Result<Vec<radix_mir_fmir::schema::WireKirKernel>, String> {
    use radix_kir_lower::CollectionKernelPlan;
    let targets = [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ];
    let mut out = Vec::new();
    for unit in units {
        if !matches!(
            unit.plan,
            CollectionKernelPlan::RowSoftmax(_)
                | CollectionKernelPlan::CausalMaskedSoftmax(_)
                | CollectionKernelPlan::RmsNormalization(_)
                | CollectionKernelPlan::LayerNormalization(_)
        ) {
            continue;
        }
        let Some(emission) = emissions.get(&unit.entry) else {
            continue;
        };
        let Ok(operands) = radix_kir_lower::recipes::row_operands(emission, &unit.plan) else {
            continue;
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = resource_elems(unit, unit_types);
        let mut lists = Vec::new();
        for target in targets.iter().filter(|target| printer_built(target)) {
            // A lowering or a capability KIR refuses leaves the kernel to its by-name refusal
            // at the call on that target alone; any other printing failure is a defect and
            // fails the build.
            let Ok(programs) = radix_kir_lower::recipes::lower_row_kernel(
                &unit.entry,
                &unit.plan,
                &operands,
                &elems,
                target,
                tier,
                radix_kir::Determinism::Bounded,
            ) else {
                continue;
            };
            if let Some(list) = wire_class_list(&programs, target, &unit.entry)? {
                lists.push(list);
            }
        }
        if lists.is_empty() {
            continue;
        }
        lists.sort_by(|a, b| a.classes[0].target.cmp(&b.classes[0].target));
        out.push(radix_mir_fmir::schema::WireKirKernel {
            entry: unit.entry.clone(),
            function: unit.function.0,
            targets: lists,
        });
    }
    out.sort_by(|a, b| a.entry.cmp(&b.entry));
    Ok(out)
}

/// Print one class program into `sink` and make its dispatch record; the
/// returned index is the module that holds the class's kernels. A Metal class
/// joins the one Metal library. NVPTX text is PTX, its own module as printed
/// (the driver JIT-compiles it; no clang, no libdevice). A binary artifact
/// (the direct gfx942 HSACO) is its own module as printed: no clang, no
/// `ld.lld`. AMDGCN LLVM IR text is materialized into its own module the way
/// the AMD image is, linking ocml when the text calls it. Text on any other
/// target is not a module: no built path materializes it.

/// Verify every earlier Metal item matches the batched module reply's entries
/// and complete dispatch record.
#[allow(dead_code)]
fn verify_metal_prior_items(
    recorded_entries: &[Vec<String>],
    recorded_dispatches: &[radix_kir::DispatchRecord],
    emitted: &[crate::device_kernels_metal::EmittedMetalProgram],
) -> Result<(), String> {
    if recorded_entries.len() != emitted.len() || recorded_dispatches.len() != emitted.len() {
        return Err(format!(
            "Metal batched library returned {} prior items, expected {} entries and {} dispatches",
            emitted.len(),
            recorded_entries.len(),
            recorded_dispatches.len()
        ));
    }
    for (index, ((expected_entries, expected_dispatch), program)) in recorded_entries
        .iter()
        .zip(recorded_dispatches)
        .zip(emitted)
        .enumerate()
    {
        if *expected_entries != program.entries {
            return Err(format!(
                "Metal batched library item {index} entries {:?} disagree with recorded class entries {:?}",
                program.entries, expected_entries
            ));
        }
        if *expected_dispatch != program.dispatch {
            return Err(format!(
                "Metal batched library item {index} dispatch record disagrees with recorded dispatch record for `{}`",
                expected_dispatch.program
            ));
        }
    }
    Ok(())
}

/// Build the first-selection isolated module map from validated Metal module
/// programs, failing closed on empty entries, empty isolated MSL, or duplicate keys.
#[allow(dead_code)]
fn build_metal_isolated_map(
    programs: &[crate::device_kernels_metal::EmittedMetalProgram],
) -> Result<std::collections::BTreeMap<String, radix_device_core::runtime::ModuleSource>, String> {
    let mut isolated = std::collections::BTreeMap::new();
    for program in programs {
        let Some(first) = program.entries.first() else {
            return Err(
                "Metal batched library program is missing its first stage entry".to_owned(),
            );
        };
        if program.isolated_msl.trim().is_empty() {
            return Err(format!(
                "Metal batched library program `{first}` is missing isolated MSL"
            ));
        }
        let source = radix_device_core::runtime::ModuleSource::new(
            program.isolated_msl.as_bytes().to_vec(),
            program.entries.clone(),
        );
        if isolated.insert(first.clone(), source).is_some() {
            return Err(format!(
                "Metal batched library returned duplicate isolated entry `{first}`"
            ));
        }
    }
    Ok(isolated)
}

/// Entries already taken in a Metal sink whose base symbol matches any stage of `program`.
#[allow(dead_code)]
fn metal_colliding_entries(
    program: &radix_kir::Program,
    taken: &std::collections::BTreeSet<String>,
) -> Vec<String> {
    if taken.is_empty() {
        return Vec::new();
    }
    let mut colliding = std::collections::BTreeSet::new();
    for stage in &program.stages {
        let ident: String = stage
            .name()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let base = format!("kir_{ident}");
        let prefix = format!("{base}_");
        for entry in taken {
            if entry == &base
                || entry.strip_prefix(&prefix).is_some_and(|suffix| {
                    !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
                })
            {
                colliding.insert(entry.clone());
            }
        }
    }
    colliding.into_iter().collect()
}

pub fn print_class_into(
    program: &radix_kir::Program,
    target: &Target,
    sink: &mut ModuleSink,
    _gpu_library: Option<&std::path::Path>,
) -> Result<(radix_kir::DispatchRecord, usize), KirRefusal> {
    use radix_device_core::runtime::ModuleSource;
    if sink.dry {
        let printed = print_for_with_metrics(
            program,
            target,
            &mut sink.metrics,
            Some(&mut sink.emitter_session),
        )
        .map_err(printer_refusal)?;
        let record = radix_kir::DispatchRecord::new(program, &printed)
            .map_err(|error| KirRefusal::internal(error.to_string()))?;
        return Ok((record, 0));
    }
    #[cfg(feature = "mir-clif")]
    if target.kind == radix_kir::TargetKind::Cranelift {
        let printed = print_for_with_metrics(
            program,
            target,
            &mut sink.metrics,
            Some(&mut sink.emitter_session),
        )
        .map_err(printer_refusal)?;
        return sink
            .print_cpu(program, target, &printed)
            .map_err(KirRefusal::internal);
    }
    #[cfg(feature = "mir-metal")]
    if target.kind == radix_kir::TargetKind::Metal {
        let taken = sink
            .metal
            .iter()
            .find(|metal| metal.target == *target)
            .map(|metal| metal_colliding_entries(program, &metal.entries))
            .unwrap_or_default();
        let printed = crate::device_kernels_metal::print_with_taken_session(
            program,
            target,
            &taken,
            &mut sink.metrics,
            &mut sink.emitter_session,
        )
        .map_err(printer_refusal)?;
        let record = radix_kir::DispatchRecord::new(program, &printed)
            .map_err(|error| KirRefusal::internal(error.to_string()))?;
        let msl = printed
            .artifact
            .text()
            .ok_or_else(|| KirRefusal::internal("Metal emitter did not return text"))?;
        let metal = if let Some(pos) = sink.metal.iter().position(|metal| metal.target == *target) {
            &mut sink.metal[pos]
        } else {
            let index = sink.modules.len();
            sink.modules.push(ModuleSource::new(Vec::new(), Vec::new()));
            sink.metal.push(MetalSink {
                target: target.clone(),
                index,
                entries: std::collections::BTreeSet::new(),
                items: Vec::new(),
                recorded_entries: Vec::new(),
                recorded_dispatches: Vec::new(),
                isolated: std::collections::BTreeMap::new(),
                finalized: None,
            });
            let pos = sink.metal.len() - 1;
            &mut sink.metal[pos]
        };
        let stage_entries: Vec<String> = printed
            .stages
            .iter()
            .map(|stage| stage.entry.clone())
            .collect();
        for entry in &stage_entries {
            metal.entries.insert(entry.clone());
        }
        metal.items.push((program.clone(), target.clone()));
        metal.recorded_entries.push(stage_entries.clone());
        metal.recorded_dispatches.push(record.clone());
        metal.finalized = None;
        if let Some(first) = stage_entries.first() {
            metal.isolated.insert(
                first.clone(),
                ModuleSource::new(msl.as_bytes().to_vec(), stage_entries),
            );
        }
        return Ok((record, metal.index));
    }
    #[cfg(all(feature = "kir-amdgcn", not(feature = "kir-amdgcn-direct")))]
    if matches!(target.kind, radix_kir::TargetKind::Amdgcn(_)) {
        let printed = crate::device_kernels_amd::print_hsaco_with_metrics(
            program,
            target,
            _gpu_library,
            &mut sink.metrics,
        )
        .map_err(printer_refusal)?;
        let record = radix_kir::DispatchRecord::new(program, &printed)
            .map_err(|error| KirRefusal::internal(error.to_string()))?;
        let radix_kir::printer::Artifact::Bytes(bytes) = printed.artifact else {
            return Err(KirRefusal::internal(
                "AMD HSACO emitter did not return bytes",
            ));
        };
        let entries = printed
            .stages
            .into_iter()
            .map(|stage| stage.entry)
            .collect();
        sink.modules.push(ModuleSource::new(bytes, entries));
        return Ok((record, sink.modules.len() - 1));
    }
    let printed = print_for_with_metrics(
        program,
        target,
        &mut sink.metrics,
        Some(&mut sink.emitter_session),
    )
    .map_err(printer_refusal)?;
    let record = radix_kir::DispatchRecord::new(program, &printed)
        .map_err(|error| KirRefusal::internal(error.to_string()))?;
    let bytes = match &printed.artifact {
        // The direct producer's HSACO: the module as printed, no clang and no `ld.lld`.
        radix_kir::printer::Artifact::Bytes(bytes) => bytes.clone(),
        radix_kir::printer::Artifact::Text(text) => match target.kind {
            // The printed PTX is the module: the driver JIT-compiles it.
            radix_kir::TargetKind::Nvptx => text.as_bytes().to_vec(),
            // Text on any other target is not a module: no built path materializes it, so it
            // is never published as one.
            _ => return Err(KirRefusal::internal("the printed text is not a module")),
        },
    };
    let entries = printed
        .stages
        .iter()
        .map(|stage| stage.entry.clone())
        .collect();
    sink.modules.push(ModuleSource::new(bytes, entries));
    Ok((record, sink.modules.len() - 1))
}

/// Lower, print and record one row kernel's class programs into `sink`.

#[allow(
    clippy::too_many_arguments,
    reason = "one row kernel's operands, types and settings, the target and the modules"
)]
fn print_row_unit(
    unit: &radix_kir_lower::KernelUnit,
    operands: &radix_kir_lower::recipes::RowOperands,
    elems: &std::collections::BTreeMap<u32, radix_kir::ScalarType>,
    target: &Target,
    tier: radix_kir::KernelTier,
    determinism: radix_kir::Determinism,
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<Vec<(radix_kir::DispatchRecord, usize)>, KirRefusal> {
    let classes = radix_kir_lower::recipes::lower_row_kernel(
        &unit.entry,
        &unit.plan,
        operands,
        elems,
        target,
        tier,
        determinism,
    )
    .map_err(|error| KirRefusal {
        reason: error.to_string(),
        class: error.class(),
    })?;
    print_programs_classified(&classes, target, sink, gpu_library)
}

/// Print and record class programs for `target` into `sink`, in order; each
/// record is paired with the index of the module that holds its kernels. The
/// list is whole or nothing: a class that refuses fails the list, and on a
/// target whose classes are one module each (NVPTX, AMDGCN) the modules the
/// classes before it pushed are withdrawn, so the session compiles no module
/// of a list that is not published.

#[allow(dead_code)]
pub(super) fn print_programs(
    classes: &[radix_kir::Program],
    target: &Target,
    sink: &mut ModuleSink,
    gpu_library: Option<&std::path::Path>,
) -> Result<Vec<(radix_kir::DispatchRecord, usize)>, String> {
    print_programs_classified(classes, target, sink, gpu_library).map_err(|error| error.reason)
}

pub(super) fn print_programs_classified(
    classes: &[radix_kir::Program],
    target: &Target,
    sink: &mut ModuleSink,
    gpu_library: Option<&std::path::Path>,
) -> Result<Vec<(radix_kir::DispatchRecord, usize)>, KirRefusal> {
    let first = sink.modules.len();
    let printed: Result<Vec<_>, KirRefusal> = classes
        .iter()
        .map(|program| print_class_into(program, target, sink, gpu_library))
        .collect();
    if printed.is_err()
        && !matches!(
            target.kind,
            radix_kir::TargetKind::Metal | radix_kir::TargetKind::Cranelift
        )
    {
        sink.modules.truncate(first);
    }
    printed
}

pub(super) fn device_refusal_class(
    class: radix_kir_lower::RefusalClass,
) -> super::session_dispatch::DeviceRefusalClass {
    match class {
        radix_kir_lower::RefusalClass::Impossible => {
            super::session_dispatch::DeviceRefusalClass::Impossible
        }
        radix_kir_lower::RefusalClass::NotYet => {
            super::session_dispatch::DeviceRefusalClass::NotYet
        }
        radix_kir_lower::RefusalClass::Internal => {
            super::session_dispatch::DeviceRefusalClass::Internal
        }
    }
}
