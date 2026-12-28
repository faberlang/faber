//! Execution of device-form MIR for CPU launch chunks (`device-runtime` only).
//!
//! The CPU device launches only through KIR: the image builder admits every kernel by KIR
//! ownership and installs the Cranelift stages ([`CpuImage::install_kir`]) under the image token,
//! so it assembles no kernel table of its own. The native-body kernel tables, ABI binding and
//! chunk execution below are the retired path, kept until the old emitters are deleted; the CPU
//! run route reaches them only through the token and the KIR stage table.
//!
//! That path took a shape-folded `ValidatedMir` with matching kernel signatures,
//! resource types, genus layouts, fault sites, and optional lane-write proofs. This module turns
//! those facts into per-entry binding tables and a process-local token artifact, then implements
//! `KernelEngine` resolution and chunk execution. It does not lower HIR, compile native code, or
//! choose a device. Device-program construction, session binding/delivery, worker scheduling,
//! and final cross-chunk overlap checks remain in their respective owners.
//!
//! Binding order is non-builtin parameters, fresh returned outputs, reduction/scan scratch, one
//! little-endian `u32` extent per tensor axis, then an optional recoverable-fault record. IDs and
//! side tables must belong to the same MIR snapshot. Grid execution is one-dimensional: linear
//! workgroup ranges and block X select global X lanes, while Y and Z are zero. Whole-call kernels
//! run once in the chunk owning workgroup zero; reduction/scan follow-up entries are no-ops because
//! the runner computes the complete reduction or canonical blocked scan in that first call. In
//! particular, CPU scans use the runner's two-pass 1,024-lane order for every worker count; this
//! engine does not split scan carries or application across workgroup chunks.
//! Private-window launches instead translate local X lanes to global tensor coordinates through
//! `window`; whole-call entries refuse such launches because their bodies have no partition-correct
//! execution form here.
//!
//! The session installs a live `CpuImage` before compiling its `faber-cpu-lanes/1/<id>` token. The
//! process registry is weak; resolved body callbacks keep their image alive. Each worker attaches a
//! private program and matching `RunnerPrepared` indexes on first use. `workspace` owns decoded
//! launch snapshots, isolated writable tensors, and reusable write buffers. Writes are captured as
//! changed element-sized byte ranges, not immediately applied to buffers. The runtime applies
//! recorded writes and refuses cross-chunk overlap; no chunk reads another's pending writes. A
//! complete lane-write proof may narrow capture, otherwise full tensors are scanned. Private
//! windows bypass the decoded launch cache and capture only their owned physical buffer spans.
//!
//! A string alternate exit matching a reflected recoverable site retains pre-fault writes and
//! records `lane + 1` in that site's slot (zero means no fault). `LaunchOrder` suppresses every
//! chunk after the earliest stopping chunk, even if workers finish out of order. Unmatched throws,
//! runner failures, malformed bindings, and codec failures return fatal error strings. Image
//! construction retains per-entry refusals, but inability to detach the program rejects the entire
//! image. Failures discovered while publishing writes are returned after order coordination;
//! they do not retroactively mark that chunk as stopped in `LaunchOrder`.
//!
//! Execution uses a fresh `BufferHost` per chunk and discards its ordinary diagnostic buffers;
//! device legality and exclusion of host effects are upstream obligations, not rechecked here.
//! The sibling `wire` module owns portable image serialization and executable identity: export
//! may read the running executable to fingerprint its build, but never exports the local token
//! as executable data. Worker caches, mutexes, the weak image registry, and pending launch writes
//! are the other local effects; no tool is invoked and no artifact file is written. Continue in
//! `session_dispatch` for launch arguments and fault delivery, `element` for codecs, and
//! `cpu_engine_test.rs` for local token, lane-boundary, and fault-order probes. These are not
//! device-equivalence proofs.

// The interpreted lane path of the CPU engine is retired (the native executor is the only
// launch path), and the cluster client ran the host program on the interpreter; their scaffolding
// is unreachable until it is deleted.
#![allow(dead_code)]

#[cfg(feature = "mir-clif")]
use super::cpu_kir::KirWriteStripes;
use super::element::{ElementKind, decode_scalar, dense_kind_of, encode_backing, unpack_genus};
use super::image::GenusArg;
use super::session_dispatch::{ExtentArg, FaultKind, FaultSite};
use radix::module::hir::DefId;
use radix::module::lexer::Interner;
use radix::module::semantic::{Type, TypeTable};
use radix_device_core::runtime::ModuleSource;
use radix_device_cpu::{
    Kernel, KernelEngine, KernelResult, LaunchContext,
    native::{self, changed_element_ranges},
};
use radix_kir_lower::device_program::KernelUnit;
use radix_kir_lower::device_program::launch_geometry::{
    MATMUL_CLASSES, grid_reduce_combine_entry, matmul_class_entry, scan_apply_entry,
    scan_carries_entry,
};
use radix_kir_lower::kernel_plan::{CollectionKernelPlan, MatMulDims};
use radix_mir::abi::{LaneWriteMap, MirKernelResourceAccess};
use radix_mir::{
    DetachedMir, MirFunction, MirFunctionId, MirKernelBuiltinInput, MirStructLayout, ValidatedMir,
};
use radix_mir_values::Value;
use radix_mir_values::dense::{DenseCell, DenseStorage};
use radix_mir_values::value::TensorValue;
use radix_types::{IndexExpr, Primitive};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};

mod window;
mod wire;
mod workspace;
use workspace::{BufferedWrite, lane_write_ranges};

/// Versioned token prefix followed by a decimal image ID; this is not compiled machine code.
const ARTIFACT_PREFIX: &str = "faber-cpu-lanes/1/";

/// Monotonic process-local image keys, independent of MIR function and device launch IDs.
static NEXT_IMAGE_ID: AtomicU64 = AtomicU64::new(1);

/// Encode an image ID as module-source bytes so source-keyed runtime caches distinguish images.
/// The token carries no program data; it is meaningful only while that image is installed.
pub fn artifact_for(id: u64) -> Vec<u8> {
    format!("{ARTIFACT_PREFIX}{id}").into_bytes()
}

/// Parse only a UTF-8 token with the expected prefix and a `u64` suffix.
/// `None` covers foreign source bytes, invalid numbers, and overflow; it does not query liveness.
pub fn image_id_of(source: &[u8]) -> Option<u64> {
    std::str::from_utf8(source)
        .ok()?
        .strip_prefix(ARTIFACT_PREFIX)?
        .parse()
        .ok()
}

/// Codec description for one non-builtin parameter in declaration/binding order.
/// Builtin locals are excluded before assigning these indices; group numbers are not modeled.
#[derive(Debug, Clone)]
pub enum CpuParam {
    /// Dense tensor buffer decoded using separately bound call-site axis extents.
    Tensor {
        /// Element byte codec selected from the resource's semantic type.
        kind: ElementKind,
        /// Number of extent scalars expected, not the flattened element count.
        rank: usize,
        /// Whether resource access permits writes that must be captured after execution.
        written: bool,
    },
    /// Inline scalar bytes rather than a tensor buffer.
    Scalar {
        /// Device representation codec, including vector lanes when supported.
        kind: ElementKind,
        /// Decode the scalar as a runner boolean for the semantic boolean type.
        as_bool: bool,
    },
    /// Inline by-value struct bytes decoded with reflected field layout.
    Class {
        /// ABI field offsets and element representations supplied by image reflection.
        layout: MirStructLayout,
        /// Struct definition in the image's semantic identity namespace.
        def: DefId,
    },
}

/// CPU execution strategy, independent of the GPU recipe's implementation strategy.
#[derive(Debug, Clone, Copy)]
pub enum CpuLanePlan {
    /// One global X lane per flattened element of tensor parameter `domain`.
    /// `domain` is a parameter/binding index, not a resource-vector index.
    Grid { domain: usize },
    /// One sequential call at lane zero, including recipes, grid reductions, and blocked scans.
    /// Builtins, if present, receive zero; any returned value fills fresh output bindings.
    Call,
}

/// Codec and size of one whole-call return, bound contiguously after ordinary parameters.
#[derive(Debug, Clone)]
pub struct CpuOutput {
    /// Element codec used for returned scalars or dense tensor storage.
    pub kind: ElementKind,
    /// `Some` is the checked product of declared shape axes, in elements (including zero).
    /// `None` is allowed only for a scan and resolves from its runtime output buffer byte length.
    pub len: Option<usize>,
}

/// Immutable execution/reflection facts for an admitted logical kernel entry.
///
/// All positional binding counts must agree with `session_dispatch`; builtin locals and write
/// maps must describe `function` in the image's program, not an earlier lowering snapshot.
#[derive(Debug)]
pub struct CpuKernel {
    /// Function ID resolved against the image's validated MIR, not a vector index.
    pub function: MirFunctionId,
    /// Logical entry name retained for error messages, even when dispatch used an alias.
    pub entry: String,
    /// Whether chunks run clamped X lanes or one whole call.
    pub plan: CpuLanePlan,
    /// Reflected parameter locals seeded from global invocation coordinates.
    pub builtins: Vec<MirKernelBuiltinInput>,
    /// Ordinary launch arguments in binding order, excluding builtin locals.
    pub params: Vec<CpuParam>,
    /// A Cranelift chunk executor for this kernel, when image assembly
    /// compiled one (feature `mir-clif`); `None` is a named refusal.
    #[cfg(feature = "mir-clif")]
    pub native: Option<Arc<crate::device::native_clif::NativeChunk>>,
    /// Optional complete lane-local write proof. `None` selects full-buffer capture.
    /// `Some` is still checked against runtime bindings/shapes by `workspace`; failed resolution
    /// falls back conservatively, and an empty proof is useful only if no writable tensor needs it.
    pub write_maps: Option<Vec<LaneWriteMap>>,
    /// Fresh returned outputs in contiguous binding order; empty for a lane grid.
    pub outputs: Vec<CpuOutput>,
    /// Scratch-binding count between outputs and extents: one for grid reduction, two for scan,
    /// zero otherwise. The CPU whole call computes the result without using those scratch bytes.
    pub scratch_slots: usize,
    /// Last binding index for the fault record; `None` when no recoverable or checked site was
    /// reflected.
    pub fault_record: Option<usize>,
    /// `(record word index, exact thrown text)` pairs in reflection order; may be empty.
    /// Duplicate text resolves to the first matching pair, not to a source location.
    pub recoverable: Vec<(u32, String)>,
    /// The record word index of each checked run-time site, in `radix_mir::checked_sites` order.
    pub checked_slots: Vec<u32>,
}

/// Shareable CPU execution image over one shape-folded, validated MIR snapshot.
///
/// Owns admitted entries, refusal reasons, dispatch aliases, and a detached master from which
/// workers obtain thread-local copies. It is not a GPU artifact or a portable serialized image.
/// Keep a strong reference through installation and module resolution; the registry is weak.
pub struct CpuImage {
    /// Process-local token/cache key, allocated from `NEXT_IMAGE_ID`.
    id: u64,
    /// Detached program available for attachment; `None` during cloning or after a clone failure.
    master: Mutex<Option<DetachedMir>>,
    /// Admitted logical entry names and immutable binding/execution tables.
    kernels: BTreeMap<String, Arc<CpuKernel>>,
    /// Runtime matmul class-entry names mapped to the logical kernel; only resolution uses them.
    aliases: BTreeMap<String, String>,
    /// First-stopping-chunk coordination for launches with recoverable fault records.
    pub order: LaunchOrder,
    /// Reduction combine and scan carries/apply names accepted as no-op callbacks.
    /// The first whole call already computes their final result.
    combine_entries: BTreeSet<String>,
    /// Per-entry admission failures, kept separate from unknown names.
    refused: BTreeMap<String, String>,
    /// Symbol arena used to decode reflected by-value struct fields.
    interner: Interner,
    /// Kernels whose native compile declined, keyed by entry, as `(source name, reason)`. Such a
    /// kernel has no executor: the run route refuses it (`ENGINE002`) before the session runs.
    #[cfg(feature = "mir-clif")]
    pub native_declines: BTreeMap<String, (String, String)>,
    /// Kernels whose launch KIR owns, compiled through the Cranelift KIR printer: set once, before
    /// the image is installed. A kernel listed here runs only through its KIR stages.
    #[cfg(feature = "mir-clif")]
    kir: OnceLock<crate::device::native_clif::KirTable>,
}

impl CpuImage {
    /// Every admitted kernel this image cannot run natively, as `(source name, reason)`.
    ///
    /// The CPU device runs lane kernels only as Cranelift-compiled chunk executors; there is no
    /// interpreted lane fallback (operator rule, 2026-11-10). A kernel without a native executor
    /// (a compile decline, a wire-restored kernel, or any kernel in a build without the
    /// native lane compiler) is listed here so the run route refuses it before anything runs.
    pub fn interpreted_kernels(&self) -> Vec<(String, String)> {
        self.kernels
            .iter()
            .filter_map(|(entry, kernel)| native_gap(self, entry, kernel))
            .collect()
    }
}

/// Why `kernel` (admitted under `entry`) has no native chunk executor, as `(source name, reason)`,
/// or `None` when it runs natively (outside private windows, which [`run_chunk`] refuses at
/// launch).
fn native_gap(image: &CpuImage, entry: &str, kernel: &CpuKernel) -> Option<(String, String)> {
    #[cfg(feature = "mir-clif")]
    {
        if kernel.native.is_some() || image.kir_serves(entry) {
            return None;
        }
        if let Some((name, decline)) = image.native_declines.get(entry) {
            return Some((name.clone(), decline.clone()));
        }
        let reason = "the native lane compiler has no executor for this kernel";
        return Some((entry.to_owned(), reason.to_owned()));
    }
    #[allow(unreachable_code)]
    {
        let _unused = (image, kernel);
        Some((
            entry.to_owned(),
            "this faber build has no native lane compiler (feature `mir-clif`)".to_owned(),
        ))
    }
}

impl std::fmt::Debug for CpuImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuImage")
            .field("id", &self.id)
            .field("kernels", &self.kernels.keys().collect::<Vec<_>>())
            .field("refused", &self.refused)
            .finish_non_exhaustive()
    }
}

/// Successful CPU admission result plus the extent-binding layout needed by the session.
///
/// The retired native-body admission published `extents` beside the kernel and then passed the
/// build to `cpu_image`. No runtime buffers or compiled modules have been allocated at this point.
pub struct CpuKernelBuild {
    /// Admitted kernel table consumed by image construction.
    pub kernel: CpuKernel,
    /// One entry per tensor axis, in parameter/axis order; empty for kernels without axes.
    pub extents: Vec<ExtentArg>,
    /// Runtime matmul class aliases; empty for other recipes.
    pub aliases: Vec<String>,
}

#[cfg(feature = "mir-clif")]
impl CpuImage {
    /// Install the KIR stages this image runs. The first call wins; a second is a defect of the
    /// caller and is refused rather than merged.
    ///
    /// # Errors
    ///
    /// The image already has a KIR table.
    pub fn install_kir(&self, table: crate::device::native_clif::KirTable) -> Result<(), String> {
        self.kir
            .set(table)
            .map_err(|_| "the CPU image already has KIR stages".to_owned())
    }

    /// Whether KIR launches this logical kernel.
    fn kir_serves(&self, entry: &str) -> bool {
        self.kir
            .get()
            .is_some_and(|table| table.served.contains(entry))
    }

    /// The compiled KIR stage printed under `entry`, if any.
    fn kir_stage(&self, entry: &str) -> Option<Arc<crate::device::native_clif::KirChunk>> {
        self.kir.get()?.stages.get(entry).cloned()
    }
}

impl CpuImage {
    /// Allocate the stable token bytes the session passes as this image's module source.
    /// This does not install the image, compile MIR, or contain the program payload.
    pub fn artifact(&self) -> Vec<u8> {
        artifact_for(self.id)
    }

    /// Return unique dispatch names in lexical order for worker-protocol numeric entry slots.
    /// Includes logical entries, matmul aliases, and no-op follow-up stages, but no refusal-only
    /// names. Empty means no resolvable entries; callers must use the same ordering at both ends.
    pub fn entry_names(&self) -> Vec<String> {
        self.kernels
            .keys()
            .chain(self.aliases.keys())
            .chain(self.combine_entries.iter())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Borrow the recorded refusal for a logical entry.
    /// `None` means no refusal was stored, not necessarily admission: unknown names also return it.
    /// Aliases and no-op follow-up entries are not looked up here.
    pub fn refusal(&self, entry: &str) -> Option<&str> {
        self.refused.get(entry).map(String::as_str)
    }

    /// The admitted kernel for an exact logical entry.
    #[cfg(feature = "mir-clif")]
    pub fn kernel(&self, entry: &str) -> Option<&Arc<CpuKernel>> {
        self.kernels.get(entry)
    }

    /// Whether the exact logical entry was admitted by image construction.
    /// Does not resolve aliases or no-op follow-up names, nor check live runtime availability.
    pub fn admits(&self, entry: &str) -> bool {
        self.kernels.contains_key(entry)
    }

    /// Attach the master for this thread and replace it with a detached deep clone under lock.
    /// No `Rc`-backed runner state is shared across workers and attachment preserves validation.
    /// Returns an error if the master is absent or cannot be detached; a detach error leaves the
    /// master slot empty. Poisoned locks are recovered rather than turned into a second panic.
    fn worker_copy(&self) -> Result<ValidatedMir<'static>, String> {
        let mut master = self.master.lock().unwrap_or_else(PoisonError::into_inner);
        let detached = master
            .take()
            .ok_or_else(|| "cpu image program is unavailable".to_owned())?;
        let attached = detached.attach();
        *master = Some(attached.detach()?);
        Ok(attached)
    }
}

/// Build an image from shape-folded validated MIR and independent per-entry admission results.
///
/// `built` must describe functions and layouts in `folded`; `interner` must resolve that program's
/// symbols. Callers must avoid collisions among logical, alias, and generated follow-up names;
/// maps otherwise overwrite equal keys without diagnosis. Failed entries are retained as refusal
/// strings without rejecting successful siblings. An empty list produces an image with no entries.
///
/// The process-local image ID distinguishes module tokens. Scan and reduction scratch counts
/// generate follow-up no-op entry names; runtime matmul aliases still resolve to the whole body.
/// This function allocates metadata and detaches a copy, but does not install or execute it.
///
/// # Errors
///
/// Returns the detachment error if `folded` borrows its interner. Per-entry errors are not returned
/// here: `CpuImage::refusal` exposes them for the image builder's admission decisions.
pub fn cpu_image(
    folded: &ValidatedMir<'_>,
    built: Vec<(String, Result<CpuKernelBuild, String>)>,
    interner: Interner,
) -> Result<CpuImage, String> {
    let mut kernels = BTreeMap::new();
    let mut aliases = BTreeMap::new();
    let mut refused = BTreeMap::new();
    let mut combine_entries = BTreeSet::new();
    for (entry, build) in built {
        match build {
            Ok(assembled) => {
                if assembled.kernel.scratch_slots == 2 {
                    combine_entries.insert(scan_carries_entry(&entry));
                    combine_entries.insert(scan_apply_entry(&entry));
                } else if assembled.kernel.scratch_slots == 1 {
                    combine_entries.insert(grid_reduce_combine_entry(&entry));
                }
                for alias in assembled.aliases {
                    if alias != entry {
                        aliases.insert(alias, entry.clone());
                    }
                }
                kernels.insert(entry, Arc::new(assembled.kernel));
            }
            Err(reason) => {
                refused.insert(entry, reason);
            }
        }
    }
    Ok(CpuImage {
        id: NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed),
        master: Mutex::new(Some(folded.detach()?)),
        kernels,
        aliases,
        order: LaunchOrder::default(),
        combine_entries,
        refused,
        interner,
        #[cfg(feature = "mir-clif")]
        native_declines: BTreeMap::new(),
        #[cfg(feature = "mir-clif")]
        kir: OnceLock::new(),
    })
}

/// Construct CPU binding metadata for one kernel and describe its required extent scalars.
///
/// `unit`, `function`, `types`, reflected `genus`/`faults`, and `builtins` must share one semantic
/// context, and `unit.function` must name `function` in the image's program. Bindings must use the
/// session's flat parameter numbering; this code uses `binding` and does not interpret groups.
/// `write_maps`, when supplied, must be complete proofs for this same device-form function.
///
/// Builtin parameter locals are removed before numbering ordinary arguments. Remaining parameters
/// need one genus or resource binding each. Fresh outputs must follow them contiguously; scratch,
/// extent scalars (parameter order, then axis order), and the fault record follow in that order.
/// Recoverable faults retain their reflected word index and text; fatal sites are not matched here.
///
/// Lane grids require a tensor domain and cannot return fresh outputs. Reductions and scans run
/// as whole calls even with lane builtins; other plans run as whole calls only without builtins.
/// The retired native-body admission supplied empty builtins when a recipe's GPU-specific ABI
/// could not be reflected but its ordinary MIR body is callable. Runtime shape validity is
/// checked at launch.
///
/// # Errors
///
/// Returns a refusal string for invalid genus bindings/types, resource bindings that collide with
/// an already-filled parameter, unbound parameters, unsupported element codecs, unavailable tensor
/// rank, shape/count overflow, noncontiguous output bindings, unsupported dynamic returned shapes
/// (except scans), an invalid grid domain, grid returns, or other plans carrying lane builtins.
/// No diagnostic is emitted. Duplicate genus rows alone overwrite the earlier layout, so callers
/// must establish genus-binding uniqueness before admission.
///
/// # Panics
///
/// Invalid type/index handles can panic in the supplied `TypeTable`; handle coherence is a caller
/// precondition, not checked as a recoverable admission failure.
pub fn cpu_kernel(
    unit: &KernelUnit,
    function: &MirFunction,
    builtins: &[MirKernelBuiltinInput],
    genus: &[GenusArg],
    faults: &[FaultSite],
    d64_site: bool,
    types: &TypeTable,
    write_maps: Option<Vec<LaneWriteMap>>,
) -> Result<CpuKernelBuild, String> {
    let builtin_locals: BTreeSet<_> = builtins.iter().map(|input| input.local).collect();
    let params: Vec<_> = function
        .params
        .iter()
        .filter(|param| !builtin_locals.contains(&param.local))
        .collect();
    let mut table: Vec<Option<CpuParam>> = vec![None; params.len()];
    for arg in genus {
        let index = arg.binding as usize;
        let param = params
            .get(index)
            .ok_or_else(|| format!("genus binding {index} is not a parameter"))?;
        let mut ty = param.ty.semantic_id();
        while let Type::Alias(_, inner) = types.get(ty) {
            ty = *inner;
        }
        if let Type::Applied(base, _) = types.get(ty) {
            ty = *base;
            while let Type::Alias(_, inner) = types.get(ty) {
                ty = *inner;
            }
        }
        let Type::Struct(def) = types.get(ty) else {
            return Err(format!("genus parameter {index} is not a genus type"));
        };
        table[index] = Some(CpuParam::Class {
            layout: arg.layout.clone(),
            def: *def,
        });
    }
    // Bindings beyond ordinary parameters are return destinations, not extra MIR arguments.
    // Keep their binding numbers until the contiguous-output ABI has been checked below.
    let mut outputs: Vec<(usize, CpuOutput)> = Vec::new();
    for resource in &unit.resources {
        let index = resource.binding.binding as usize;
        let Some(param) = params.get(index) else {
            outputs.push((
                index,
                returned_output(
                    &unit.plan,
                    resource.version.element_ty.semantic_id(),
                    resource.version.shape.as_deref(),
                    types,
                )?,
            ));
            continue;
        };
        if table[index].is_some() {
            return Err(format!("parameter {index} is bound twice"));
        }
        let kind = ElementKind::of(types, resource.version.element_ty.semantic_id())
            .map_err(|unsupported| unsupported.message)?;
        table[index] = Some(match types.get(param.ty.semantic_id()) {
            Type::Tensor(_, shape) => CpuParam::Tensor {
                kind,
                rank: resource
                    .version
                    .shape
                    .as_ref()
                    .map(Vec::len)
                    .or_else(|| tensor_rank(types, *shape))
                    .ok_or_else(|| format!("tensor parameter {index} has no declared rank"))?,
                written: resource.access != MirKernelResourceAccess::Read,
            },
            ty => CpuParam::Scalar {
                kind,
                as_bool: matches!(ty, Type::Primitive(Primitive::Bool)),
            },
        });
    }
    let params = table
        .into_iter()
        .enumerate()
        .map(|(index, param)| param.ok_or_else(|| format!("parameter {index} has no binding")))
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = order_outputs(params.len(), outputs)?;
    let plan = match &unit.plan {
        CollectionKernelPlan::LaneGrid { head_axes, .. } if !head_axes.is_empty() => {
            return Err("whole-head lane launches require the KIR CPU route".to_owned());
        }
        CollectionKernelPlan::LaneGrid {
            source_resource, ..
        } => {
            if !outputs.is_empty() {
                return Err(
                    "a lane-grid kernel's returned result has no CPU lane form; write a `mut` parameter"
                        .to_owned(),
                );
            }
            let domain = source_resource
                .and_then(|index| unit.resources.get(index))
                .map(|resource| resource.binding.binding as usize)
                .filter(|index| matches!(params.get(*index), Some(CpuParam::Tensor { .. })))
                .ok_or_else(|| "the lane domain is not a tensor parameter".to_owned())?;
            CpuLanePlan::Grid { domain }
        }
        // A CPU call evaluates the entire reduction/scan node itself. Scan block totals, prefixes,
        // and offset application are handled by the runner in canonical order, so the no-op scan
        // follow-up entries do not partition scan work across chunks. Scratch slots remain in the
        // binding table to preserve the session ABI.
        CollectionKernelPlan::GridReduce { .. } | CollectionKernelPlan::Scan { .. } => {
            CpuLanePlan::Call
        }
        _ if builtins.is_empty() => CpuLanePlan::Call,
        other => {
            return Err(format!(
                "plan {} with lane builtins has no CPU lane form yet",
                plan_name(other)
            ));
        }
    };
    let mut extents = Vec::new();
    for (index, param) in params.iter().enumerate() {
        if let CpuParam::Tensor { rank, .. } = param {
            let binding = u32::try_from(index).map_err(|_| "too many parameters".to_owned())?;
            for axis in 0..*rank {
                extents.push(ExtentArg {
                    tensor_binding: binding,
                    axis: u32::try_from(axis).map_err(|_| "tensor rank overflows".to_owned())?,
                });
            }
        }
    }
    let scratch_slots = match unit.plan {
        CollectionKernelPlan::Scan { .. } => 2,
        CollectionKernelPlan::GridReduce { .. } => 1,
        _ => 0,
    };
    let recoverable: Vec<(u32, String)> = faults
        .iter()
        .filter_map(|site| match &site.kind {
            FaultKind::Recoverable(text) => Some((site.id, text.clone())),
            FaultKind::Fatal => None,
        })
        .collect();
    // Checked run-time sites (a conversion without a default, a panic) follow the constant
    // throws and precede the `d64` site in the record (`radix_mir::checked_sites`); a lane that
    // fails one writes its slot like a recoverable throw, and the host reads the site's kind.
    let checked = radix_mir::checked_sites(function, types).len();
    let first_checked = faults
        .len()
        .checked_sub(checked + usize::from(d64_site))
        .ok_or_else(|| "fault record has fewer sites than the kernel's checks".to_owned())?;
    let checked_slots = (first_checked..first_checked + checked)
        .map(|slot| u32::try_from(slot).map_err(|_| "fault site overflows".to_owned()))
        .collect::<Result<Vec<_>, _>>()?;
    // Keep this positional calculation in lockstep with the session: a recoverable record comes
    // after all shape scalars, not alongside the resource that happened to trigger the fault.
    let fault_record = (!recoverable.is_empty() || !checked_slots.is_empty())
        .then(|| params.len() + outputs.len() + scratch_slots + extents.len());
    let aliases = match &unit.plan {
        CollectionKernelPlan::TiledMatMul(plan)
            if matches!(plan.dims, MatMulDims::Runtime { .. }) =>
        {
            MATMUL_CLASSES
                .iter()
                .map(|class| matmul_class_entry(&unit.entry, *class))
                .collect()
        }
        _ => Vec::new(),
    };
    Ok(CpuKernelBuild {
        kernel: CpuKernel {
            function: unit.function,
            entry: unit.entry.clone(),
            plan,
            builtins: builtins.to_vec(),
            #[cfg(feature = "mir-clif")]
            native: None,
            params,
            write_maps,
            outputs,
            scratch_slots,
            fault_record,
            recoverable,
            checked_slots,
        },
        extents,
        aliases,
    })
}

/// Require returned buffers to occupy exactly the slots following ordinary parameters.
///
/// Resource-vector order need not be binding order, so sort by binding before checking for gaps
/// or duplicates. An empty list is valid; the first noncontiguous index returns a refusal.
fn order_outputs(
    parameter_count: usize,
    mut outputs: Vec<(usize, CpuOutput)>,
) -> Result<Vec<CpuOutput>, String> {
    outputs.sort_by_key(|(index, _)| *index);
    for (position, (index, _)) in outputs.iter().enumerate() {
        if *index != parameter_count + position {
            return Err(format!("returned result binding {index} is out of order"));
        }
    }
    Ok(outputs.into_iter().map(|(_, output)| output).collect())
}

/// Select a return codec and checked flattened count without allocating an output buffer.
///
/// A declared empty shape means one element; a zero axis means zero elements if the preceding
/// products fit. Scans and run-time row operations (softmax, RMS and layer norm, whose result has
/// its source's run-time shape) may leave `len` unresolved: `record_outputs` obtains their count
/// from the bound span at launch. Unsupported codecs, shape overflow, and other absent shapes
/// refuse.
fn returned_output(
    plan: &CollectionKernelPlan,
    element_ty: radix_types::TypeId,
    shape: Option<&[u64]>,
    types: &TypeTable,
) -> Result<CpuOutput, String> {
    let kind = ElementKind::of(types, element_ty).map_err(|unsupported| unsupported.message)?;
    let len = match shape {
        Some(shape) => Some(
            shape
                .iter()
                .try_fold(1usize, |n, extent| {
                    n.checked_mul(usize::try_from(*extent).ok()?)
                })
                .ok_or_else(|| "a returned result shape overflows".to_owned())?,
        ),
        None if matches!(plan, CollectionKernelPlan::Scan { .. }) || is_runtime_row_op(plan) => {
            None
        }
        None => {
            return Err("a returned result with a run-time shape has no CPU form".to_owned());
        }
    };
    Ok(CpuOutput { kind, len })
}

/// Whether a plan is a row operation over run-time extents, whose result keeps its source's shape.
fn is_runtime_row_op(plan: &CollectionKernelPlan) -> bool {
    use radix_kir_lower::kernel_plan::RowOpDims;
    let dims = match plan {
        CollectionKernelPlan::RowSoftmax(plan) => plan.dims,
        CollectionKernelPlan::CausalMaskedSoftmax(plan) => plan.dims,
        CollectionKernelPlan::RmsNormalization(plan) => plan.dims,
        CollectionKernelPlan::LayerNormalization(plan) => plan.dims,
        _ => return false,
    };
    matches!(dims, RowOpDims::Runtime { .. })
}

/// Resolve declared tensor rank, not runtime extent values.
/// Scalar index expressions imply rank one and tuples imply their arity. Inferred or unspecified
/// shapes return `None`, so admission refuses them unless the resource carries a concrete shape.
fn tensor_rank(types: &TypeTable, shape: radix_types::IndexId) -> Option<usize> {
    match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => Some(1),
        IndexExpr::Tuple(dims) => Some(dims.len()),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

fn elapsed_ns(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Use the leading debug variant name only for human-readable refusal text, not identity.
fn plan_name(plan: &CollectionKernelPlan) -> String {
    let debug = format!("{plan:?}");
    debug
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or_default()
        .to_owned()
}

/// Process-wide token-to-image resolver used by CPU sessions.
///
/// The registry holds weak references so installation alone cannot retain a completed image.
/// Resolved body callbacks capture a strong image reference; follow-up no-ops need no image.
/// Invalid, uninstalled, or expired tokens and unknown entries resolve to `None`, not a fallback.
#[derive(Default)]
pub struct CpuLaneEngine {
    /// Installed image IDs; expired entries are removed on subsequent installations.
    images: Mutex<BTreeMap<u64, Weak<CpuImage>>>,
}

impl CpuLaneEngine {
    /// Return a shared handle to the lazily initialized process-wide engine.
    /// This creates no image and starts no runtime workers.
    pub fn shared() -> Arc<Self> {
        static ENGINE: OnceLock<Arc<CpuLaneEngine>> = OnceLock::new();
        Arc::clone(ENGINE.get_or_init(Arc::default))
    }

    /// Serialize a live installed image's device-form MIR and execution metadata through `wire`.
    ///
    /// `source` must contain a local token for an image still strongly owned by its caller or a
    /// resolved body callback. The returned bytes carry a version, payload digest, and executable
    /// identity, not the token; import requires the same executable build. Export clones the
    /// master under lock and may read the executable for its cached fingerprint. It writes no file.
    ///
    /// # Errors
    ///
    /// Returns a string for a foreign/malformed token, absent/expired image, unavailable master,
    /// non-reconstructible layouts, inconsistent interner, serialization, or executable-read error.
    pub fn export_module(&self, source: &ModuleSource) -> Result<Vec<u8>, String> {
        let id = image_id_of(source.source())
            .ok_or_else(|| "module is not a CPU image token".to_owned())?;
        let image = self
            .images
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .and_then(Weak::upgrade)
            .ok_or_else(|| "CPU image is not installed".to_owned())?;
        image.export_portable()
    }

    /// Return the live image's lexical dispatch-name order used for portable worker entry slots.
    ///
    /// Includes aliases and no-op stages, excludes refusal-only names, and may be empty. The
    /// corresponding portable import reconstructs this order; this call performs no serialization.
    ///
    /// # Errors
    ///
    /// Returns a string for a foreign/malformed token or an absent/expired installed image.
    pub fn module_entries(&self, source: &ModuleSource) -> Result<Vec<String>, String> {
        let id = image_id_of(source.source())
            .ok_or_else(|| "module is not a CPU image token".to_owned())?;
        let image = self
            .images
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .and_then(Weak::upgrade)
            .ok_or_else(|| "CPU image is not installed".to_owned())?;
        Ok(image.entry_names())
    }

    /// Register a weak image reference before its token is compiled by the session.
    /// The caller must retain a strong reference until resolution. Also prunes expired registry
    /// entries; poisoned registry locks are recovered rather than panicked on.
    pub fn install(&self, image: &Arc<CpuImage>) {
        let mut images = self.images.lock().unwrap_or_else(PoisonError::into_inner);
        images.retain(|_, image| image.strong_count() > 0);
        images.insert(image.id, Arc::downgrade(image));
    }
}

impl KernelEngine for CpuLaneEngine {
    /// The write-target slots of a KIR stage whose stores the stripe proof
    /// covers, when the stage binds no fault record. Only such slots may be
    /// lent the live buffer: a fault-record stage's recoverable-stop
    /// contract relies on dropping later chunks' recorded writes, which an
    /// in-place write cannot do, and non-KIR kernels have no disjoint-store
    /// proof. Empty is every other entry.
    fn direct_write_slots(&self, source: &ModuleSource, entry: &str) -> Vec<usize> {
        let Some(image) = image_id_of(source.source()).and_then(|id| {
            self.images
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&id)?
                .upgrade()
        }) else {
            return Vec::new();
        };
        if image.combine_entries.contains(entry) {
            return Vec::new();
        }
        #[cfg(feature = "mir-clif")]
        if let Some(stage) = image.kir_stage(entry) {
            if stage.signature().fault_record.is_some() {
                return Vec::new();
            }
            return stage
                .write_stripes()
                .map_or_else(Vec::new, KirWriteStripes::slots);
        }
        Vec::new()
    }

    /// A lane-grid entry runs any lane interval its chunk is given (`chunk_lanes` reads the
    /// context's lane interval), so the runtime may cut it below a workgroup. A whole call and
    /// a generated no-op stage run once and are not cut.
    fn lane_granular(&self, source: &ModuleSource, entry: &str) -> bool {
        let Some(image) = image_id_of(source.source()).and_then(|id| {
            self.images
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&id)?
                .upgrade()
        }) else {
            return false;
        };
        if image.combine_entries.contains(entry) {
            return false;
        }
        // A KIR stage runs any lane interval of its grid (the printed body adds the chunk's
        // position to its window itself).
        #[cfg(feature = "mir-clif")]
        if image.kir_stage(entry).is_some() {
            return true;
        }
        let entry = image.aliases.get(entry).map_or(entry, String::as_str);
        image
            .kernels
            .get(entry)
            .is_some_and(|kernel| matches!(kernel.plan, CpuLanePlan::Grid { .. }))
    }

    /// Resolve a live installed token, accepting generated no-op stages before logical aliases.
    /// `None` means malformed/foreign source, a missing or expired image, or an unknown entry.
    /// Body callbacks retain their program facts; follow-up no-op callbacks need no retained image.
    fn resolve(&self, source: &ModuleSource, entry: &str) -> Option<Kernel> {
        let id = image_id_of(source.source())?;
        let image = self
            .images
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)?
            .upgrade()?;
        if image.combine_entries.contains(entry) {
            return Some(Arc::new(|context: &mut LaunchContext| {
                context.record_cpu_idle();
                Ok(())
            }));
        }
        #[cfg(feature = "mir-clif")]
        if let Some(stage) = image.kir_stage(entry) {
            let entry = entry.to_owned();
            return Some(Arc::new(move |context: &mut LaunchContext| {
                run_kir_chunk(&entry, &stage, context)
            }));
        }
        let entry = image.aliases.get(entry).map_or(entry, String::as_str);
        let kernel = Arc::clone(image.kernels.get(entry)?);
        Some(Arc::new(move |context: &mut LaunchContext| {
            run_chunk(&image, &kernel, context)
        }))
    }
}

/// A thread-safe decoded tensor backing. Tensor descriptors are reconstructed locally so the
/// runner's `Rc` wrappers never cross worker threads.
#[derive(Clone)]
struct SharedTensorInput {
    data: Arc<DenseCell>,
    shape: Vec<i64>,
}

impl SharedTensorInput {
    fn capture(value: &Value) -> Option<Self> {
        let Value::Tensor(tensor) = value else {
            return None;
        };
        let tensor = tensor.borrow();
        let data = Arc::clone(&tensor.data);
        data.mark_shared_read_only();
        Some(Self {
            data,
            shape: tensor.shape.clone(),
        })
    }

    fn worker_value(&self) -> Option<Value> {
        let tensor =
            TensorValue::try_contiguous_shared(Arc::clone(&self.data), self.shape.clone())?;
        Some(Value::Tensor(Rc::new(RefCell::new(tensor))))
    }
}

/// Launch-wide decoded immutable tensor inputs plus completion accounting for worker chunks.
pub struct SharedLaunchInputs {
    expected_chunks: u64,
    finished_chunks: BTreeSet<u64>,
    tensors: Vec<Option<SharedTensorInput>>,
}

impl SharedLaunchInputs {
    pub fn new(expected_chunks: u64, params: usize) -> Self {
        Self {
            expected_chunks: expected_chunks.max(1),
            finished_chunks: BTreeSet::new(),
            tensors: vec![None; params],
        }
    }

    pub fn tensor_arg(
        &mut self,
        index: usize,
        decode: impl FnOnce() -> Result<Value, String>,
    ) -> Result<Value, String> {
        let slot = self
            .tensors
            .get_mut(index)
            .ok_or_else(|| format!("immutable tensor argument {index} is out of range"))?;
        if let Some(shared) = slot {
            return shared
                .worker_value()
                .ok_or_else(|| format!("shared tensor argument {index} has an invalid shape"));
        }
        let decoded = decode()?;
        *slot = Some(
            SharedTensorInput::capture(&decoded)
                .ok_or_else(|| format!("immutable tensor argument {index} did not decode"))?,
        );
        Ok(decoded)
    }
}

static SHARED_LAUNCH_INPUTS: OnceLock<Mutex<BTreeMap<(u64, u64), SharedLaunchInputs>>> =
    OnceLock::new();

/// Ensures the launch-wide snapshot is released even when shape setup, decoding, or execution
/// fails. Every dispatched chunk participates, including chunks with no lanes.
struct SharedLaunchGuard {
    key: (u64, u64),
    chunk: u64,
}

impl SharedLaunchGuard {
    fn enter(image: u64, context: &LaunchContext, params: usize) -> Self {
        let key = (image, context.launch_snapshot_id());
        let launches = SHARED_LAUNCH_INPUTS.get_or_init(|| Mutex::new(BTreeMap::new()));
        let mut launches = launches.lock().unwrap_or_else(PoisonError::into_inner);
        launches
            .entry(key)
            .or_insert_with(|| SharedLaunchInputs::new(context.chunk_count(), params));
        Self {
            key,
            chunk: context.chunk_index(),
        }
    }
}

impl Drop for SharedLaunchGuard {
    fn drop(&mut self) {
        let Some(launches) = SHARED_LAUNCH_INPUTS.get() else {
            return;
        };
        let mut launches = launches.lock().unwrap_or_else(PoisonError::into_inner);
        let retire = if let Some(entry) = launches.get_mut(&self.key) {
            entry.finished_chunks.insert(self.chunk);
            entry.finished_chunks.len() as u64 >= entry.expected_chunks
        } else {
            false
        };
        if retire {
            launches.remove(&self.key);
        }
    }
}

/// Run a chunk speculatively, then decide whether its outcome belongs to the launch prefix.
/// Recoverable throws retain writes through the throwing lane; later chunks publish nothing.
/// Unsuppressed fatal execution failures propagate as strings for runtime launch failure handling.
/// Write/output/fault publication can also fail after the stop decision: these failures propagate
/// to the runtime but are not new stop reports. This function is not a write transaction.
fn run_chunk(
    image: &Arc<CpuImage>,
    kernel: &CpuKernel,
    context: &mut LaunchContext,
) -> KernelResult {
    // Admitted scans execute their complete exact-prefix walk in the chunk owning lane zero;
    // the carries/apply aliases remain no-ops, just as for the reference whole-call plan.
    #[cfg(feature = "mir-clif")]
    if let Some(native) = kernel
        .native
        .as_ref()
        .filter(|_| context.window().is_none())
    {
        return run_native_chunk_entry(kernel, native, context);
    }
    // No interpreted lane fallback (operator rule, 2026-11-10): the run route refuses a kernel
    // without a native executor before the session runs; this refuses what only a launch shows
    // (a private-window launch), and is the backstop for any route that skipped that check.
    let reason = if context.window().is_some() {
        "private-window launches have no native lane executor".to_owned()
    } else {
        native_gap(image, &kernel.entry, kernel).map_or_else(
            || "the kernel has no native lane executor".to_owned(),
            |(_, reason)| reason,
        )
    };
    // KernelResult carries prose only; the runtime lifts these facts into HostError args.
    context.record_fault_fact("code", crate::exit_status::LANE_INTERPRETER_CODE);
    context.record_fault_fact("issue", "refused");
    context.record_fault_fact("kernel", kernel.entry.clone());
    context.record_fault_fact("detail", reason.clone());
    Err(format!(
        "{}: refusing to run kernel `{}` on the interpreted lane engine: {reason}",
        crate::exit_status::LANE_INTERPRETER_CODE,
        kernel.entry
    ))
}

/// Record a recoverable fault as a little-endian `lane + 1` word at byte offset `site * 4`.
///
/// Zero remains the no-fault sentinel. `LaunchOrder` ensures only the earliest stopping chunk
/// publishes a record; site IDs must be valid word indices in the session's bound fault buffer.
/// Missing records, an unrepresentable nonzero lane word, or invalid write bindings return errors.
/// This queues a buffer write; the session dispatcher, not this function, delivers the fault.
fn record_fault(
    kernel: &CpuKernel,
    context: &mut LaunchContext,
    site: u32,
    lane: u32,
) -> KernelResult {
    let record = kernel
        .fault_record
        .ok_or_else(|| format!("kernel `{}` has no fault record", kernel.entry))?;
    let word = lane
        .checked_add(1)
        .ok_or_else(|| "lane index exceeds 32 bits".to_owned())?;
    let offset = usize::try_from(site).map_err(|_| "fault site overflows".to_owned())? * 4;
    let before = context
        .buffer(record)?
        .get(offset..offset + 4)
        .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| "fault site exceeds its record".to_owned())?;
    let word = if before == 0 { word } else { before.min(word) };
    context.write(record, offset, &word.to_le_bytes())
}

/// Coordinate the earliest stopping chunk independently of worker completion order.
///
/// Each chunk reports its execution outcome or an unwind before reporting, then waits for all
/// lower indices to report. A later chunk suppresses both its writes and its errors if any lower
/// chunk stopped. This does not serialize execution or the recording of disjoint writes; final
/// application order belongs to the runtime.
///
/// Progress relies on runtime scheduling: chunk indices are handed out in increasing order, so
/// every lower chunk has already started or finished before a higher one waits. The caller must
/// provide one turn per chunk, consistent counts, and a process-unique launch snapshot ID.
#[derive(Default)]
pub struct LaunchOrder {
    /// Stop reports indexed by process-unique launch snapshot ID; removed when every turn has ended.
    launches: Mutex<BTreeMap<u64, OrderState>>,
    /// Notification after each report, paired with the `launches` mutex.
    reported: Condvar,
}

/// Shared reports and lifetime accounting for one active runtime launch ID.
pub struct OrderState {
    /// Report slots in chunk-index order: `None` until reported, then whether that chunk stopped.
    stopped: Vec<Option<bool>>,
    /// Number of dropped turns; the last one removes the launch's state.
    ended: usize,
}

impl LaunchOrder {
    /// Reserve this chunk's report obligation without blocking or allocating the shared state.
    /// Requires `chunk < chunk_count` and consistent, addressable counts from the runtime.
    pub fn join(&self, launch: u64, chunk: u64, chunk_count: u64) -> Turn<'_> {
        Turn {
            order: self,
            launch,
            chunk: usize::try_from(chunk).unwrap_or(usize::MAX),
            count: usize::try_from(chunk_count).unwrap_or(usize::MAX),
            reported: false,
        }
    }

    /// Recover poisoned order state so an unwinding chunk cannot strand later waiters.
    pub fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, OrderState>> {
        self.launches.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// RAII report obligation for one chunk; unwinding must wake later waiters too.
pub struct Turn<'a> {
    /// Shared coordination state; outlives every turn of this launch.
    order: &'a LaunchOrder,
    /// Process-unique launch snapshot identity, shared by all runtimes executing the snapshot.
    launch: u64,
    /// Global chunk index, including all logical partitions.
    chunk: usize,
    /// Total number of chunks, identical for every turn of this launch.
    count: usize,
    /// Whether a stop bit has been published; `false` at drop means unwinding/early exit.
    reported: bool,
}

impl Turn<'_> {
    /// Publish the stop bit before waking waiters; the first report allocates all chunk slots.
    /// This records completion of execution, not completion of pending-write publication.
    pub fn report(&mut self, stopped: bool) {
        let mut launches = self.order.lock();
        let state = launches.entry(self.launch).or_insert_with(|| OrderState {
            stopped: vec![None; self.count],
            ended: 0,
        });
        if let Some(slot) = state.stopped.get_mut(self.chunk) {
            *slot = Some(stopped);
        }
        self.reported = true;
        self.order.reported.notify_all();
    }

    /// Report this outcome, then wait for all lower reports.
    /// `true` means a lower chunk stopped and the caller must discard this chunk's entire outcome.
    /// `false` permits publication, including this chunk's own pre-throw writes and fault record.
    pub fn commit(&mut self, stopped: bool) -> bool {
        self.report(stopped);
        let mut launches = self.order.lock();
        loop {
            let lower = launches
                .get(&self.launch)
                .map(|state| &state.stopped[..self.chunk.min(state.stopped.len())]);
            match lower {
                Some(lower) if lower.iter().all(Option::is_some) => {
                    return lower.contains(&Some(true));
                }
                Some(_) => {}
                None => return true,
            }
            launches = self
                .order
                .reported
                .wait(launches)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Drop for Turn<'_> {
    /// Treat an unreported turn as stopped, then release its share of the launch state.
    /// The guard remains alive through write recording, so cleanup cannot race a waiting turn.
    fn drop(&mut self) {
        // A chunk that never reported (it panicked) stopped.
        if !self.reported {
            self.report(true);
        }
        let mut launches = self.order.lock();
        if let Some(state) = launches.get_mut(&self.launch) {
            state.ended += 1;
            if state.ended >= self.count {
                launches.remove(&self.launch);
            }
        }
    }
}

/// Decode one shape slot per ordinary parameter, with `None` for scalar/genus arguments.
///
/// Extents follow parameters, outputs, and scratch, each as exactly four inline little-endian
/// bytes representing `u32`. Values widen to nonnegative `i64` runner axes. Missing/mistyped
/// bindings or wrong byte lengths return errors; tensor capacity is checked by argument decoding.
fn tensor_shapes(
    kernel: &CpuKernel,
    context: &LaunchContext,
) -> Result<Vec<Option<Vec<i64>>>, String> {
    let mut next = kernel.params.len() + kernel.outputs.len() + kernel.scratch_slots;
    let mut shapes = Vec::with_capacity(kernel.params.len());
    for param in &kernel.params {
        let CpuParam::Tensor { rank, .. } = param else {
            shapes.push(None);
            continue;
        };
        let mut shape = Vec::with_capacity(*rank);
        for _ in 0..*rank {
            let bytes: [u8; 4] = context
                .bytes(next)?
                .try_into()
                .map_err(|_| format!("extent argument {next} is not 4 bytes"))?;
            shape.push(i64::from(u32::from_le_bytes(bytes)));
            next += 1;
        }
        shapes.push(Some(shape));
    }
    Ok(shapes)
}

/// Resolve this chunk's half-open linear X-lane range.
///
/// Whole calls select `0..1` only when workgroup zero belongs to this chunk, otherwise `0..0`.
/// Grids use block X (at least one) and clamp to the domain's checked shape product. Missing domain
/// shape or negative/overflowing extents return errors. Ordinary grids check the last included
/// lane against `u32`; windowed grids check their local range before adding the global origin.
/// The caller must supply ordered window endpoints and globally representable X coordinates;
/// that latter bound is not rechecked after translation. Whole calls refuse windows in
/// `execute_chunk`. The launch geometry must be one-dimensional as expected by this engine.
fn chunk_lanes(
    kernel: &CpuKernel,
    context: &LaunchContext,
    shapes: &[Option<Vec<i64>>],
) -> Result<std::ops::Range<u64>, String> {
    match kernel.plan {
        CpuLanePlan::Call => Ok(if context.workgroups().contains(&0) {
            0..1
        } else {
            0..0
        }),
        CpuLanePlan::Grid { domain } => {
            let shape = shapes
                .get(domain)
                .and_then(Option::as_ref)
                .ok_or_else(|| "lane domain has no shape".to_owned())?;
            let elements =
                tensor_element_count(shape).map_err(|reason| format!("lane domain {reason}"))?;
            let elements = u64::try_from(elements)
                .map_err(|_| "lane domain element count overflows".to_owned())?;
            if let Some(window) = context.window() {
                if window.lane_end > elements {
                    return Err("private lane range exceeds domain".to_owned());
                }
                let local = grid_chunk_lanes(context.lanes(), window.lane_end - window.lane_start)?;
                Ok(window.lane_start + local.start..window.lane_start + local.end)
            } else {
                grid_chunk_lanes(context.lanes(), elements)
            }
        }
    }
}

/// Multiply nonnegative signed extents with address-space overflow checks.
/// An empty shape has one element (empty product); any zero axis makes the product zero unless
/// an earlier multiplication already overflowed. Negative axes and overflow return short reasons.
pub fn tensor_element_count(shape: &[i64]) -> Result<usize, &'static str> {
    shape.iter().try_fold(1usize, |count, extent| {
        let extent = usize::try_from(*extent).map_err(|_| "has a negative extent")?;
        count.checked_mul(extent).ok_or("element count overflows")
    })
}

/// Clamp a chunk's launch-grid lane interval (whole workgroups' lanes, or a cut inside them) to
/// the domain. Require the last included lane, not the exclusive endpoint, to fit in `u32`: this
/// permits lane `u32::MAX` while rejecting any larger live lane. Empty ranges need no
/// representable lane.
pub fn grid_chunk_lanes(
    chunk: std::ops::Range<u64>,
    elements: u64,
) -> Result<std::ops::Range<u64>, String> {
    let lanes = chunk.start.min(elements)..chunk.end.min(elements);
    if !lanes.is_empty() {
        u32::try_from(lanes.end - 1).map_err(|_| "lane index exceeds 32 bits".to_owned())?;
    }
    Ok(lanes)
}

/// Decode ordinary launch arguments in parameter order, excluding scratch/extents/fault slots.
///
/// `shapes` must have one slot per parameter, as produced by `tensor_shapes`, and `interner` must
/// match genus definition/layout facts. Tensor bindings use buffer views, scalar and genus
/// bindings use inline bytes. A private-window tensor keeps its logical shape but receives a
/// translated view over only the physical span, delegated to `window`. Missing/wrong bindings
/// and failed codecs return named errors; a shorter `shapes` vector can panic at tensor indexing.
fn decode_args(
    kernel: &CpuKernel,
    context: &LaunchContext,
    shapes: &[Option<Vec<i64>>],
    interner: &Interner,
) -> Result<Vec<Value>, String> {
    decode_args_inner(kernel, context, shapes, interner, None)
}

/// Decode arguments while reusing launch-wide immutable tensor backings. The launch map lock
/// serializes only initial decoding; each worker receives its own non-`Send` tensor handle.
fn decode_args_shared(
    kernel: &CpuKernel,
    context: &LaunchContext,
    shapes: &[Option<Vec<i64>>],
    interner: &Interner,
    key: (u64, u64),
) -> Result<Vec<Value>, String> {
    decode_args_inner(kernel, context, shapes, interner, Some(key))
}

fn shared_tensor_arg(
    key: (u64, u64),
    index: usize,
    decode: impl FnOnce() -> Result<Value, String>,
) -> Result<Value, String> {
    let launches = SHARED_LAUNCH_INPUTS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut launches = launches.lock().unwrap_or_else(PoisonError::into_inner);
    let entry = launches
        .get_mut(&key)
        .ok_or_else(|| "CPU shared launch inputs expired before decoding".to_owned())?;
    entry.tensor_arg(index, decode)
}

fn decode_args_inner(
    kernel: &CpuKernel,
    context: &LaunchContext,
    shapes: &[Option<Vec<i64>>],
    interner: &Interner,
    shared_key: Option<(u64, u64)>,
) -> Result<Vec<Value>, String> {
    let mut args = Vec::with_capacity(kernel.params.len());
    for (index, param) in kernel.params.iter().enumerate() {
        let value = match param {
            CpuParam::Tensor { kind, written, .. } => {
                let shape = shapes[index]
                    .clone()
                    .ok_or_else(|| format!("tensor argument {index} has no shape"))?;
                if context.window().is_some() {
                    window::decode_window_tensor(context, index, *kind, shape)?
                } else if !written {
                    if let Some(key) = shared_key {
                        shared_tensor_arg(key, index, || {
                            decode_tensor(context.buffer(index)?, *kind, shape)
                                .ok_or_else(|| format!("tensor argument {index} does not decode"))
                        })?
                    } else {
                        decode_tensor(context.buffer(index)?, *kind, shape)
                            .ok_or_else(|| format!("tensor argument {index} does not decode"))?
                    }
                } else {
                    decode_tensor(context.buffer(index)?, *kind, shape)
                        .ok_or_else(|| format!("tensor argument {index} does not decode"))?
                }
            }
            CpuParam::Scalar { kind, as_bool } => {
                decode_scalar(context.bytes(index)?, *kind, *as_bool)
                    .ok_or_else(|| format!("scalar argument {index} does not decode"))?
            }
            CpuParam::Class { layout, def } => {
                unpack_genus(context.bytes(index)?, layout, *def, interner)?
            }
        };
        args.push(value);
    }
    Ok(args)
}

/// Copy the shape-sized prefix of a buffer view into owned, contiguous runner storage.
/// Extra trailing bytes are ignored. Negative/overflowing shape products, short buffers, byte-size
/// overflow, or invalid element/tensor construction return `None`; empty tensors are permitted.
pub fn decode_tensor(bytes: &[u8], kind: ElementKind, shape: Vec<i64>) -> Option<Value> {
    let len = tensor_element_count(&shape).ok()?;
    let byte_len = len.checked_mul(kind.width())?;
    if bytes.len() < byte_len {
        return None;
    }
    let bytes = &bytes[..byte_len];
    let storage = match dense_kind_of(kind) {
        Some(dense) => {
            let mut storage = DenseStorage::zeros(dense, len);
            storage.write_le_bytes(0..len, bytes).then_some(storage)?
        }
        None => DenseStorage::Values(kind.decode(bytes).ok()?),
    };
    let tensor = TensorValue::try_contiguous_typed(storage, shape)?;
    Some(Value::Tensor(Rc::new(RefCell::new(tensor))))
}

/// Queue changed whole-element ranges for writable tensor parameters after a whole call.
///
/// Scalars and read-only tensors are ignored. Mutable rebindings must leave offset-zero,
/// contiguous tensors whose encoded backing fits the original bound view; shorter encodings
/// leave trailing bytes untouched. Invalid values, strided views, codec failures, growth, or
/// rejected context writes return errors. Nothing is applied to runtime buffers here.
fn record_writes(kernel: &CpuKernel, context: &mut LaunchContext, args: &[Value]) -> KernelResult {
    for (index, param) in kernel.params.iter().enumerate() {
        let CpuParam::Tensor {
            kind,
            written: true,
            ..
        } = param
        else {
            continue;
        };
        let Some(Value::Tensor(tensor)) = args.get(index) else {
            return Err(format!("written argument {index} is not a tensor"));
        };
        let mut after = Vec::new();
        {
            // A body that rebinds the parameter leaves a fresh tensor here: it
            // must be the dense contiguous form of the bound one.
            let tensor = tensor.borrow();
            let contiguous = TensorValue::try_contiguous_strides(&tensor.shape);
            if tensor.offset != 0 || Some(&tensor.strides) != contiguous.as_ref() {
                return Err(format!(
                    "kernel `{}` left written argument {index} as a strided view",
                    kernel.entry
                ));
            }
            encode_backing(*kind, &tensor.data, &mut after)
                .ok_or_else(|| format!("written argument {index} does not encode"))?;
        }
        let ranges = {
            let before = context.buffer(index)?;
            if before.len() < after.len() {
                return Err(format!("written argument {index} grew"));
            }
            changed_element_ranges(&before[..after.len()], &after, kind.width())
        };
        for range in ranges {
            context.write(index, range.start, &after[range])?;
        }
    }
    Ok(())
}

/// Queue a whole call's normal return into fresh outputs, recording only changed elements.
///
/// No outputs means the return is ignored, including `None`. One output takes the complete value;
/// several require a tuple of exactly that arity. Scan lengths absent at admission resolve from
/// element-aligned output buffer spans. Wrong return shape/arity, codec failure, undersized
/// buffers, or rejected context writes return errors; trailing capacity is not overwritten.
fn record_outputs(
    kernel: &CpuKernel,
    context: &mut LaunchContext,
    returned: Option<Value>,
) -> KernelResult {
    if kernel.outputs.is_empty() {
        return Ok(());
    }
    let values = match (returned, kernel.outputs.len()) {
        (Some(value), 1) => vec![value],
        (Some(Value::Tuple(values)), count) if values.len() == count => values,
        _ => {
            return Err(format!(
                "kernel `{}` did not return its {} result(s)",
                kernel.entry,
                kernel.outputs.len()
            ));
        }
    };
    let base = kernel.params.len();
    for (position, (output, value)) in kernel.outputs.iter().zip(values).enumerate() {
        let index = base + position;
        let mut resolved = output.clone();
        if resolved.len.is_none() {
            let bytes = context.buffer(index)?.len();
            if !bytes.is_multiple_of(output.kind.width()) {
                return Err("scan output binding is not an element-aligned span".to_owned());
            }
            resolved.len = Some(bytes / output.kind.width());
        }
        let bytes = encode_output(&resolved, &value).ok_or_else(|| {
            format!(
                "kernel `{}` result {position} does not encode",
                kernel.entry
            )
        })?;
        let ranges = {
            let before = context.buffer(index)?;
            if before.len() < bytes.len() {
                return Err(format!(
                    "kernel `{}` result {position} overflows its buffer",
                    kernel.entry
                ));
            }
            changed_element_ranges(&before[..bytes.len()], &bytes, output.kind.width())
        };
        for range in ranges {
            context.write(index, range.start, &bytes[range])?;
        }
    }
    Ok(())
}

/// Encode a returned tensor with offset zero, contiguous strides, and exactly the output count,
/// or a scalar when that count is one. Shape axes need not match a particular declared vector.
///
/// `None` means unresolved length, byte-count overflow/reservation failure, incompatible backing
/// or scalar codec, a strided tensor, or a count mismatch. No runtime buffer is touched.
pub fn encode_output(output: &CpuOutput, value: &Value) -> Option<Vec<u8>> {
    let len = output.len?;
    let byte_len = len.checked_mul(output.kind.width())?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_len).ok()?;
    if let Value::Tensor(tensor) = value {
        let tensor = tensor.borrow();
        let contiguous = TensorValue::try_contiguous_strides(&tensor.shape)?;
        if tensor.offset != 0 || tensor.strides != contiguous || tensor.data.len() != len {
            return None;
        }
        encode_backing(output.kind, &tensor.data, &mut bytes)?;
    } else if len == 1 {
        bytes = super::element::encode_scalar(value, output.kind)?;
    } else {
        return None;
    }
    Some(bytes)
}

/// Run one chunk through its Cranelift executor behind the frozen native
/// boundary (feature `mir-clif`). Lane derivation reuses the interpreted
/// engine's `tensor_shapes`/`chunk_lanes`, so both engines always agree on
/// the interval; windowed launches stay on the interpreted path. The boundary records the
/// chunk's setup, body and publication times and the lanes its body ran.
#[cfg(feature = "mir-clif")]
fn run_native_chunk_entry(
    kernel: &CpuKernel,
    native: &Arc<crate::device::native_clif::NativeChunk>,
    context: &mut LaunchContext,
) -> KernelResult {
    let shapes = tensor_shapes(kernel, context)?;
    let lanes = chunk_lanes(kernel, context, &shapes)?;
    let start = u32::try_from(lanes.start)
        .map_err(|_| "native chunk lane start exceeds 32 bits".to_owned())?;
    let end =
        u32::try_from(lanes.end).map_err(|_| "native chunk lane end exceeds 32 bits".to_owned())?;
    let entry = native.entry();
    // The compiler's lane-write proof, resolved to this chunk's lanes, bounds
    // what the wrapper seeds and diffs: a chunk costs its own lanes, not the
    // size of the buffers it is bound to. No proof means whole views.
    let extents = match kernel.plan {
        CpuLanePlan::Grid { domain } => {
            lane_write_ranges(kernel, context, &shapes, domain, start, end)
        }
        CpuLanePlan::Call => None,
    };
    native::run_native_chunk_within(
        context,
        &kernel.entry,
        native.signature(),
        lanes,
        extents.as_ref(),
        |call| execute_native_chunk(entry, start..end, call, native.signature()),
    )
}

#[cfg(all(feature = "test-device", feature = "mir-clif"))]
pub static KIR_CHUNK_STRIPED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(all(feature = "test-device", feature = "mir-clif"))]
pub static KIR_CHUNK_STRIDE4_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// KIR chunks that took the direct-write path: a write target was lent the
/// live buffer instead of private scratch. Test-only proof that the fast
/// path engages for stripe stages without a fault record.
#[cfg(all(feature = "test-device", feature = "mir-clif"))]
pub static KIR_CHUNK_DIRECT_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Run one chunk of a KIR stage through its Cranelift executor behind the frozen native
/// boundary (feature `mir-clif`). The chunk's lane interval is the launch grid's own
/// (`context.lanes()`): a KIR stage states its launch exactly, so there is no lane domain to
/// clamp to. A private-window launch is refused by name unless the stage was lowered with a
/// `SplitLanes` window and slab origins. A stage that carries the lane-write proof seeds and
/// diffs only the element ranges its chunk's lanes own; every other stage keeps whole views.
#[cfg(feature = "mir-clif")]
fn run_kir_chunk(
    entry: &str,
    stage: &Arc<crate::device::native_clif::KirChunk>,
    context: &mut LaunchContext,
) -> KernelResult {
    if context.window().is_some() && !stage.is_windowed() {
        context.record_fault_fact("code", crate::exit_status::LANE_INTERPRETER_CODE);
        context.record_fault_fact("issue", "refused");
        context.record_fault_fact("kernel", entry.to_owned());
        return Err(format!(
            "{}: refusing to run KIR stage `{entry}` in a private-window launch: the printed \
body has no window origin",
            crate::exit_status::LANE_INTERPRETER_CODE
        ));
    }
    let lanes = context.lanes();
    let extents = stage.write_stripes().map(|stripes| {
        stripes.resolve(lanes.clone(), |slot| {
            let width = stage.signature().element_of.get(slot).copied().flatten()?;
            let width = usize::try_from(width).ok().filter(|width| *width != 0)?;
            // A direct slot holds no snapshot, so the view length comes
            // from the binding, not from buffer bytes.
            Some(context.buffer_len(slot).ok()? / width)
        })
    });
    #[cfg(all(feature = "test-device", feature = "mir-clif"))]
    if let (Some(stripes), Some(_)) = (stage.write_stripes(), extents.as_ref()) {
        KIR_CHUNK_STRIPED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if stripes.targets().iter().any(|&(_, stride)| stride == 4) {
            KIR_CHUNK_STRIDE4_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(all(feature = "test-device", feature = "mir-clif"))]
    if stage
        .signature()
        .element_of
        .iter()
        .enumerate()
        .any(|(index, width)| width.is_some() && context.is_direct(index))
    {
        KIR_CHUNK_DIRECT_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let chunk = stage.entry();
    // A fault names the logical kernel, as the native path names it.
    let entry = stage.kernel();
    native::run_native_chunk_within(
        context,
        entry,
        stage.signature(),
        lanes,
        extents.as_ref(),
        |call| {
            let lanes = call.lanes();
            let (args, args_len) = call.as_raw_parts();
            let mut status = [0u32; 4];
            // SAFETY: the call owns live packed rows matching the stage's ABI,
            // and the KIR status has four writable words.
            unsafe {
                chunk(
                    lanes.start,
                    lanes.end,
                    args.cast(),
                    args_len,
                    status.as_mut_ptr(),
                )
            };
            native::ChunkStatus {
                kind: status[0],
                lane: u64::from(status[1]) | (u64::from(status[3]) << 32),
                detail: status[2],
            }
        },
    )
}

/// Convert one native chunk call to the kernel module's ABI and run it.
///
/// # Safety
///
/// The entry is called inside `run_native_chunk`'s closure, where every
/// descriptor view is live for the call's duration; the compiled body writes
/// only through the scratch pointers it received.
#[cfg(feature = "mir-clif")]
fn execute_native_chunk(
    entry: radix_mir_clif::kernel::ChunkEntry,
    lanes: std::ops::Range<u32>,
    call: &mut native::ChunkCall,
    signature: &native::NativeSignature,
) -> native::ChunkStatus {
    use radix_mir_clif::kernel::abi::PackedArgRepr;
    // Each descriptor already carries the launch signature's width in the
    // ABI's zero-for-read-only convention: `run_native_chunk_within` fills
    // `PackedArg.element` from `element_of`, the same table
    // `native_element_width` reads, so the rows need no per-call rebuild.
    for (index, arg) in call.args().iter().enumerate() {
        debug_assert_eq!(
            arg.element,
            native_element_width(signature, index),
            "descriptor element width must match the launch signature"
        );
    }
    let (args, args_len) = call.as_raw_parts();
    let mut status = [0u32; 3];
    // SAFETY: `PackedArg` and `PackedArgRepr` share one frozen `#[repr(C)]`
    // layout — equal size, alignment and field offsets, pinned by the
    // `packed_arg_layout_tests` module at the end of this file — so the
    // call's rows cast as the repr. The entry runs inside
    // `run_native_chunk_within`'s call scope, where every descriptor view is
    // live, the chunk exclusively holds the arguments, and the body writes
    // only through the scratch pointers it received; `status` is a live
    // three-word record for the duration.
    unsafe {
        entry(
            lanes.start,
            lanes.end,
            args.cast::<PackedArgRepr>(),
            args_len,
            status.as_mut_ptr(),
        )
    };
    native::ChunkStatus {
        kind: status[0],
        lane: if status[1] == u32::MAX {
            native::LANE_NONE
        } else {
            u64::from(status[1])
        },
        detail: status[2],
    }
}

/// Translate the launch signature's optional write width to the packed ABI's
/// zero-for-read-only representation without allocating a per-chunk table.
#[cfg(feature = "mir-clif")]
pub fn native_element_width(signature: &native::NativeSignature, index: usize) -> u32 {
    signature
        .element_of
        .get(index)
        .copied()
        .flatten()
        .unwrap_or(0)
}

#[cfg(all(test, feature = "device-runtime", feature = "mir-clif"))]
#[path = "packed_arg_layout_test.rs"]
mod packed_arg_layout_tests;
