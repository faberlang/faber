//! Package-level MIR composition and in-memory interpreted routes.
//!
//! `driver` takes package analysis, qualifies it for MIR, plans CLI input, resolves links,
//! lowers units, and validates the merged result before lending it to a consumer. Per-module
//! lowering lives in `radix-mir-lower`; node definitions and validation live in `radix-mir`.
//! Unit-local definition/type/symbol identities must travel with their matching arenas and
//! side tables: `link`, `lower`, `sources`, and `remap` establish the merged namespaces. The
//! callback-scoped `PreparedPackageMir` and `LoweredMirUnit` describe the same preparation;
//! a bare `MirProgram` cannot replace the validation context or lowering metadata.
//!
//! This module owns the public carriers and explicit product callbacks in `MirSeams`, not
//! product device sessions or external target toolchains. `image` constructs an in-memory carrier;
//! `routes` writes scena metadata and invokes the supplied runner host. A scena artifact retains
//! a source entry for recompilation. A known requirement name is not proof of executable support.
//! The `package-mir` feature exposes this module; `runner` additionally enables deferred
//! import-linked compile-time evaluation, and `device` enables AIR backward-companion generation.
//!
//! Unsupported package, CLI, image, and runner shapes return diagnostics rather than fallback
//! output. Filesystem access occurs in analysis, image, manifest, and route helpers; callbacks
//! and the supplied `Host` can add product effects, including tool execution or process exit.
//! The compiler's artifact writers do not launch target toolchains themselves. See
//! `mir_canonicalize` for the shared post-merge call rewrite and `routes` for admission,
//! selection precedence, and runtime-error/statistics transport.
#![allow(dead_code)] // Binary and library targets exercise different package runner surfaces.

#[cfg(feature = "device")]
mod air_backward;
#[cfg(not(feature = "device"))]
#[path = "air_backward_stub.rs"]
mod air_backward;
mod air_specialize;
/// CLI record/dispatch planning and semantic-type import into the entry arena.
pub(crate) mod cli_plan;
/// Supported CLI value forms and their lowered runtime record representation.
pub(crate) mod cli_values;
/// Conversion of package MIR, lowering, and runner failures to diagnostics.
pub(crate) mod diag;
#[cfg(test)]
mod diag_test;
/// Qualification, linking, lowering, and callback-scoped validation orchestration.
pub(crate) mod driver;
/// In-memory MIR carrier construction and runtime context reconstruction.
pub(crate) mod image;
mod kernel_import_calls;
/// Reachable namespace/library link planning and HIR member-call rewriting.
pub(crate) mod link;
/// Per-unit lowering and coherent merge of program identities, arenas, and side tables.
pub(crate) mod lower;
#[doc(hidden)]
pub use lower::take_local_host_mir_cache_hits;
#[doc(hidden)]
pub use lower::take_local_host_mir_lowering_calls;
#[doc(hidden)]
pub use lower::take_mir_section_cache_hits;
/// Source-backed artifact metadata, trusted output paths, and filesystem writes.
pub(crate) mod manifest;
mod native_cli;
mod nominal_remap;
#[cfg(feature = "mir-clif")]
/// Linked scratch-function execution for deferred imported compile-time initializers.
pub(crate) mod praefixum_link;
#[cfg(all(test, feature = "mir-clif"))]
#[path = "praefixum_link_test.rs"]
mod praefixum_link_test;
/// Program-text symbol translation into the merged interner.
pub(crate) mod remap;

#[cfg(test)]
mod link_order_test;
#[cfg(test)]
mod remap_test;
#[cfg(test)]
mod runtime_extent_itera_link_test;

#[cfg(test)]
mod remap_sentinel_test;

/// Runtime name declaration and catalog recognition, not host capability probing.
pub(crate) mod requirements;
/// Public artifact builders and fail-closed image runner selection/admission.
pub(crate) mod routes;
/// Selected unit-local source-definition rewrites into the package namespace.
pub(crate) mod sources;

use crate::LibraryImportBinding;
use crate::analyze::{AnalysisSeams, AnalyzedProgram, AnalyzedProgramNode, ModuleId};
use crate::import_graph::{ImportResolution, resolve_import};
use crate::library::{
    LibraryInterfaceCache, LibraryResolver, library_cached_analysis, library_cached_file_interface,
    with_library_cached_analysis_mut,
};

// Product policy enters through callbacks rather than compiler-owned ambient defaults.

/// Resolve the effective MIR analysis target from explicit configuration and package metadata.
///
/// The product callback owns precedence and manifest reads. Unsupported or unreadable target
/// metadata must return a diagnostic, never silently choose another target.
pub type ExecutedLaneTarget =
    fn(&Config, &Path) -> Result<radix_module::codegen::Target, Box<radix_module::Diagnostic>>;

/// Construct a library interface/analysis cache with the config's target and locale policy.
///
/// The product supplies locale loading; package analysis and lowering may reuse the cache only
/// when its analysis policy matches. The callback has no diagnostic return channel of its own.
pub type LibraryCacheForConfig = fn(&Config) -> LibraryInterfaceCache;

/// Read and project a package's device manifest policy into compiler-owned data.
///
/// Returns diagnostics for invalid/unreadable policy. An undeclared device surface is represented
/// by the default config, not by an error; this callback may read package metadata.
pub type DeviceConfigForInput = fn(&Path) -> Result<DeviceManifestConfig, Vec<Diagnostic>>;

/// Construct an optional FMIR device section from the same prepared/lowered package snapshot.
///
/// The path labels diagnostics. `Ok(None)` means no payload is supplied, including products with
/// no enabled device payload builder. Backend artifacts and any construction effects belong to
/// the callback; failures return diagnostics and must prevent the image from being emitted.
pub type DeviceSectionBuilder = fn(
    &PreparedPackageMir<'_>,
    &LoweredMirUnit<'_>,
    &Path,
) -> Result<Option<FmirDeviceSection>, Vec<Diagnostic>>;

/// Explicit product inputs for package MIR analysis, image construction, and execution routes.
///
/// Function pointers keep compiler composition independent of product caches, locale loaders,
/// and device-session implementations. Supply mutually consistent target and library policies;
/// these callbacks are not a promise that any selected backend is compiled in or runnable.
/// Constructing or copying the bundle invokes none of them. Invocation may perform I/O or build
/// device artifacts; callback panics propagate through the preparation and route wrappers.
#[derive(Clone, Copy)]
pub struct MirSeams {
    /// Package-analysis policy, including the library resolver used to build import contracts.
    pub analysis: AnalysisSeams,
    /// Effective MIR analysis target resolution, including product manifest precedence.
    pub executed_lane_target: ExecutedLaneTarget,
    /// Library cache construction under the selected driver config.
    pub library_cache_for_config: LibraryCacheForConfig,
    /// Explicit device-manifest projection for source-built packages.
    pub device_config_for_input: DeviceConfigForInput,
    /// Optional device payload construction during image assembly.
    pub device_section_builder: DeviceSectionBuilder,
    /// Caller toolchain version, available to product seam implementations.
    pub toolchain_version: &'static str,
}
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCallee, MirClosureCallee, MirClosureEnvironment, MirClosureEnvironmentId, MirClosureValue,
    MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirOperand, MirOptionChainLink,
    MirOptionOp, MirPlace, MirProgram, MirProjection, MirProviderKind, MirRuntimeCall,
    MirStatement, MirStatementKind, MirSwitchCase, MirTerminator, MirTerminatorKind, MirType,
    MirValue, MirValueKind, validate_program,
};
use radix_mir_fmir::{
    FmirDeviceSection, FmirDeviceSelection, PACKAGE_MIR_ARTIFACT_VERSION, is_known_host_requirement,
};
/// Lowering-owned program/proof carrier shared by package preparation and consumers.
pub(crate) use radix_mir_lower::lower::LoweredMirUnit;
use radix_mir_lower::lower::{
    MirRuntimeRecordField, MirRuntimeRecordValue, MirTensorEdgePolicyMetadata,
    MirTensorEdgePolicySelector, lower_analyzed_unit,
};
use radix_mir_values::{Host, RunnerKernelPolicy};
use radix_module::cli::{
    CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType,
};
use radix_module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix_module::driver::Config;
use radix_module::file_interface::{InterfaceLibraryIdentity, InterfaceNominalKind};
use radix_module::hir::{
    DefId, HirBlock, HirCallArg, HirCatch, HirConst, HirExpression, HirExpressionKind, HirId,
    HirItem, HirItemKind, HirLiteral, HirMatchArm, HirObjectField, HirOptionalChainKind,
    HirStatement, HirStatementKind,
};
use radix_module::lexer::{Interner, Symbol};
use radix_module::semantic::{
    IndexExpr, Primitive, Resolver, SymbolKind, Type, TypeId, TypeTable, TypeTableSnapshot,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Per caller/import binding/member, the synthetic function source used by HIR call rewriting.
type NamespaceCallTargets = HashMap<(PathBuf, DefId, String), DefId>;
/// Visible member spellings for each caller's namespace binding; empty sets export nothing.
type NamespaceExports = HashMap<(PathBuf, DefId), BTreeSet<String>>;
/// Original unit-local definition to merged package source; absent keys preserve the source.
type SourceRewrites = HashMap<(PathBuf, DefId), DefId>;
/// Const-member references keyed like namespace calls but deliberately kept in a separate map.
/// A const member must not be rewritten as a callable just because its spelling matches.
type NamespaceDataMemberTargets = HashMap<(PathBuf, DefId, String), DefId>;
/// Per caller, imported nominal/method to linked function source. The HIR rewrite turns a
/// receiver call into `Path(synthetic)(receiver, args)`; each caller has its own nominal IDs.
type MethodCallTargets = HashMap<PathBuf, HashMap<(DefId, String), DefId>>;
/// CLI record values keyed by the `TypeId` in the owning unit's type table.
type CliRecordFieldsByType = HashMap<TypeId, Vec<MirRuntimeRecordField>>;
/// CLI record plans kept per unit until lowering imports their types into the merged arena.
type CliEntryRecords = HashMap<PathBuf, CliRecordFieldsByType>;

/// Start of the package linker's synthetic source range, owned by `radix_types`.
/// Kept above HIR-lowering allocation ranges so rewritten calls cannot alias imports or locals.
pub use radix_types::PACKAGE_MIR_SYNTHETIC_DEF_BASE;
/// Stable target spelling for source-backed package MIR artifacts, not the FMIR image formats.
pub const PACKAGE_MIR_TARGET_NAME: &str = "scena";
/// Artifact subdirectory below a package's `target` directory.
pub const PACKAGE_MIR_ARTIFACT_DIR: &str = "faber-mir";
/// Metadata filename for the source-backed scena artifact.
pub const PACKAGE_MIR_MANIFEST_FILE: &str = "image.toml";
/// Paths returned after writing a source-backed scena manifest.
///
/// No compiled program is retained. Running this artifact checks manifest markers and recompiles
/// its private stored entry path; the source checkout must still be available. Paths are not
/// guaranteed to remain valid if files are moved or removed after construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageMirArtifact {
    /// Created artifact directory under the discovered package root.
    pub root: PathBuf,
    /// Written metadata file checked before the source entry is recompiled.
    pub manifest_path: PathBuf,
    /// Entry chosen during preparation; not re-read from the manifest at execution time.
    entry: PathBuf,
}

/// Requested kernel execution posture, distinct from actual backend availability or admission.
///
/// Selection-aware source runner routes force host-form lowering for a reference/CPU override.
/// Loaded-image routes cannot re-lower: these requests only choose runner policy there. GPU
/// execution belongs to the product's in-process device session, not these FMIR runner routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceSelection {
    /// Defer backend choice to the consuming product's capability policy. Does not probe here;
    /// runner routes admit this only for images without a device section and refuse kernels.
    Auto,
    /// Explicit sequential host reference execution, never an implicit fallback from a GPU.
    Interpreter,
    /// Explicit CPU request. A product device session may use workers; these package runner
    /// routes execute sequentially and request host-form kernels when lowering source.
    Cpu,
    /// Explicit Metal request; runner-only routes reject it rather than silently use the CPU.
    Metal,
    /// Explicit CUDA request; runner-only routes reject it rather than silently use the CPU.
    Cuda,
    /// Explicit AMD request; runner-only routes reject it rather than silently use the CPU.
    Amd,
}

impl DeviceSelection {
    /// Parse a selection from its stable spelling (`auto` / `interpreter` /
    /// `cpu` / `metal` / `cuda` / `amd`). Matching is exact and case-sensitive; an unknown or empty
    /// spelling returns `None`, not `Auto`. No capability probe is performed.
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling {
            "auto" => Some(Self::Auto),
            "interpreter" => Some(Self::Interpreter),
            "cpu" => Some(Self::Cpu),
            "metal" => Some(Self::Metal),
            "cuda" => Some(Self::Cuda),
            "amd" => Some(Self::Amd),
            _ => None,
        }
    }

    /// Return the stable command/diagnostic spelling accepted by `from_spelling`.
    /// This reports the request, not a resolved or available backend.
    #[must_use]
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Interpreter => "interpreter",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Amd => "amd",
        }
    }

    /// Return the source-lowering posture associated with this request.
    ///
    /// Reference/CPU requests select ordinary host functions; other requests select device form.
    /// This does not mutate config or MIR. Source selection-aware routes apply the host override;
    /// image routes cannot re-lower, and other callers must apply it themselves.
    #[must_use]
    pub const fn kernel_lowering(self) -> radix_types::KernelLowering {
        match self {
            Self::Interpreter | Self::Cpu => radix_types::KernelLowering::Host,
            Self::Auto | Self::Metal | Self::Cuda | Self::Amd => {
                radix_types::KernelLowering::Device
            }
        }
    }

    /// Select the runner's kernel policy: execute only for explicit reference/CPU requests.
    /// This does not admit a device image or change already-lowered MIR; routes check separately.
    #[must_use]
    pub const fn kernel_policy(self) -> RunnerKernelPolicy {
        match self {
            Self::Interpreter | Self::Cpu => RunnerKernelPolicy::Execute,
            Self::Auto | Self::Metal | Self::Cuda | Self::Amd => RunnerKernelPolicy::Refuse,
        }
    }
}

/// Prepared package metadata lent alongside a matching validated `LoweredMirUnit` by the driver.
///
/// Produced only after qualification, CLI planning, merging, and validation succeed. The lifetime
/// marker ties this carrier to preparation without borrowing the lowered program's arenas. The
/// public fields are owned metadata, so retaining a cloned path does not retain the validated
/// program or its context. Device fields are the product's manifest projection, not proof of a
/// built device payload.
pub struct PreparedPackageMir<'a> {
    /// Wall nanoseconds in source package analysis. Reconstructed package routes report zero.
    pub timing: MirPreparationTiming,
    /// Compilation authority from the effective config: explicit device declarations only, or
    /// additionally proved eligible functions. Independent of the requested execution backend.
    pub device_mode: radix_types::DeviceMode,
    /// Selected analyzed entry node's path, used for diagnostics and source-backed execution.
    /// Uses the package graph's spelling; it is not a portable artifact-relative identity.
    pub entry_path: PathBuf,
    /// Paths of analyzed package nodes, not linked library sources. Builders sort their displayed
    /// identities when serializing; this vector itself is not a portable ordering contract.
    pub source_paths: Vec<PathBuf>,
    /// Sorted unique runtime names collected from the CLI plan and block-level runtime calls.
    /// Empty means none were collected, not that the host is unnecessary.
    pub runtime_requirements: Vec<String>,
    /// Non-error diagnostics retained from package analysis and qualification (warnings and
    /// advisories). Errors stop preparation before this carrier exists; a successful consumer
    /// that renders diagnostics surfaces these instead of dropping them silently.
    pub analysis_diagnostics: Vec<Diagnostic>,
    /// Constant CLI exit status, if planning found one; `None` means no recorded constant status.
    pub cli_exit_code: Option<i32>,
    /// The entry's generated `--help` text for a native process entry; `None` when the entry is
    /// not a single-command CLI. A native executable only recognizes a help request and prints
    /// this text, since its arguments are not parsed at build time.
    pub native_help: Option<String>,
    /// Named manifest inputs converted by the product to `f32` vectors; empty declares none.
    pub device_inputs: BTreeMap<String, Vec<f32>>,
    /// Declared device request, if any; `None` leaves selection to the consuming route's default.
    pub device_selection: Option<DeviceSelection>,
    /// Whether the product saw an explicit device surface, even if optional values are absent.
    /// The payload builder uses this as opt-in; it differs from `device_selection.is_some()`.
    pub device_declared: bool,
    /// Tie the carrier to the driver's callback lifetime without borrowing a specific arena.
    _marker: std::marker::PhantomData<&'a ()>,
}

/// Source package-analysis and subsequent MIR preparation wall clocks.
///
/// `package_analysis_ns` covers package analysis before linking. `mir_lowering_ns` covers
/// qualification, CLI planning, linking, HIR-to-MIR lowering, and MIR validation. Reconstructed
/// package routes have no source-analysis interval and report zero for that field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MirPreparationTiming {
    /// Source package analysis time, or zero for reconstructed package inputs.
    pub package_analysis_ns: u64,
    /// Qualification/linking/lowering/validation time following analysis.
    pub mir_lowering_ns: u64,
}

/// Compiler-owned device policy projected by a product manifest reader.
///
/// Default values mean no inputs, no selection, and no declared device surface.
/// This carrier does not validate backend availability or enforce relationships among its fields;
/// the product reader and image builder own those checks.
#[derive(Default)]
pub struct DeviceManifestConfig {
    /// Input bindings in deterministic name order; an empty map declares no data inputs.
    pub inputs: BTreeMap<String, Vec<f32>>,
    /// Optional explicit request; `None` leaves route/payload defaults in force.
    pub selection: Option<DeviceSelection>,
    /// Explicit device-surface opt-in, independent of whether input/selection values are present.
    pub declared: bool,
}

/// Owned, unvalidated execution data assembled from lowered package MIR.
///
/// Keep the type snapshot, interner strings, MIR, and validation metadata from the
/// same assembly. `image` reconstructs arenas and obtains a fresh
/// validation token before running. Public construction alone establishes no validation proof.
pub struct FmirPackageImage {
    /// Explicit role, visibility, origin, and safety facts keyed by this program's function IDs.
    /// Source assembly drops rows for removed functions.
    /// Missing rows do not prove host-only code. Keep this table coherent when rewriting MIR;
    /// the image runner currently neither applies these facts to validation nor dispatches them.
    pub device_function_metadata: radix_mir::device::MirDeviceFunctionMetadataMap,
    /// Compilation authority retained from preparation, not an
    /// execution-backend selection. The image runner does not redo eligibility analysis.
    pub device_mode: radix_types::DeviceMode,
    /// Attribution path for reconstruction, admission, and runtime errors.
    pub diagnostic_path: PathBuf,
    /// Origin/format label for diagnostics, not an execution capability.
    pub format: FmirPackageImageFormat,
    /// Declared runtime names checked against the catalog before execution; empty is permitted.
    pub runtime_requirements: Vec<String>,
    /// Optional constant CLI status applied only after success with no integer entry result.
    /// Both runner paths give an integer return priority, truncating it to `i32` for `host.exit`.
    /// `None` requests no fallback exit; a requested exit does not return to the route caller.
    pub exit_code: Option<i32>,
    /// Semantic type arena snapshot whose slots give meaning to the program's `TypeIds`.
    pub types: TypeTableSnapshot,
    /// Symbol strings in ID order; rebuilding must preserve this ordering.
    pub interner: Vec<String>,
    /// MIR to revalidate against the reconstructed arenas and accompanying metadata.
    pub program: MirProgram,
    /// Optional device payload. Presence affects runner admission but does not establish an
    /// executable device route; explicit reference/CPU requests may still use the host runner.
    pub device: Option<FmirDeviceSection>,
    /// Stored source-content hashes used in device identity. Source-built images collect these
    /// only with a device payload. Empty means no hashes were carried, not that source contents
    /// were independently verified.
    pub source_hashes: Vec<String>,
    /// Aggregate, closure, intrinsic-receiver, and other validation side tables for the program.
    /// Source-built carriers snapshot them for revalidation.
    pub validation: FmirValidationMetadata,
}

/// Origin label used when reporting image errors; all variants still require validation to run.
#[derive(Clone, Copy)]
pub enum FmirPackageImageFormat {
    /// Constructed directly from a lowered package, retaining in-memory validation side tables.
    Source,
}

/// Link policy selected by the driver, independent of the requested kernel backend.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PackageMirConsumer {
    /// Inline eligible library bodies into the package for interpreted execution.
    Interpreted,
    /// Keep library calls provider-backed for the external target's own handling.
    ExternalTarget,
}

/// Explicit scope for a package test MIR link.
///
/// Roots come from `AnalyzedProgram::roots`, not the requested function list, and must be
/// nonempty. The linker retains their local import closure plus the named remapping host, then
/// resolves each requested original HIR definition to exactly one merged MIR function. Missing
/// or ambiguous function sources return diagnostics. An empty function list requests no IDs,
/// not an empty linked program. The default scope has an empty anchor and must be filled before
/// linking a normal package; this carrier performs no validation on construction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TestPackageScope {
    /// Named remapping/type-identity host; must identify an analyzed package node. It is retained
    /// even when outside the roots' local import closure.
    pub remap_anchor: PathBuf,
    /// Original `(module path, HIR definition)` identities to resolve after merged lowering.
    /// Paths must use the package node spelling; definitions must exist in retained units and
    /// have a unique lowered body. Duplicate requests share a map key in the returned result.
    pub functions: Vec<(PathBuf, radix_module::hir::DefId)>,
}

impl TestPackageScope {
    /// Test-link scope from an analyzed program: explicit program roots plus
    /// one named remapping host. Copies the program's test remapping anchor and retains the
    /// requested function list unchanged; this constructor does not verify path membership or
    /// that definitions exist. The linked-test driver checks those facts and roots reachability.
    #[must_use]
    pub fn for_program(
        package: &AnalyzedProgram,
        functions: Vec<(PathBuf, radix_module::hir::DefId)>,
    ) -> Self {
        Self {
            remap_anchor: package.test_remap_anchor(),
            functions,
        }
    }
}

/// Original `(module path, HIR definition)` to merged MIR function identity for requested tests.
///
/// Keys use the same path spelling as `TestPackageScope::functions`; values belong only to the
/// linked program lent with the map. An empty request can yield an empty map. Do not reuse values
/// in another program or assume IDs are function-vector offsets.
pub type TestFunctionIds = HashMap<(PathBuf, radix_module::hir::DefId), radix_mir::MirFunctionId>;

/// CLI lowering decisions; a default plan introduces no records, dispatch, or runtime schema.
#[derive(Default)]
struct CliPackagePlan {
    /// Unit-local record types and values to materialize during entry/command lowering.
    entry_records: CliEntryRecords,
    /// Selected mounted subcommand, or no dispatcher for a root/non-CLI/check-only plan.
    dispatch: Option<CliDispatchPlan>,
    /// Planned constant CLI status; absent when no such status is available.
    exit_code: Option<i32>,
    /// Whether requirement collection must declare access to program arguments.
    uses_cli_runtime: bool,
    /// The entry's generated `--help` text for a native process entry, rendered by the shared
    /// help renderer; absent when the entry is not a single-command CLI.
    native_help: Option<String>,
    native_cli_record: Option<(TypeId, Symbol, Symbol)>,
    /// Native subcommand dispatch: the entry's interned route descriptor and each command's
    /// function spelling in descriptor order. Absent for every other plan.
    native_cli_dispatch: Option<NativeCliDispatch>,
    /// Native CLI records for same-unit command arguments, keyed by command function name symbol:
    /// the record type, private provider name, and interned field descriptor.
    native_cli_records: HashMap<Symbol, (TypeId, Symbol, Symbol)>,
}

/// A native process entry that selects one subcommand at runtime.
#[derive(Clone)]
struct NativeCliDispatch {
    /// Compiler-only dispatcher provider identity.
    provider: Symbol,
    /// Interned route descriptor consumed by the dispatch process provider.
    route: Symbol,
    /// Command function spellings in route order.
    commands: Vec<String>,
}

/// Select when CLI values become concrete, without conflating checking with empty runtime argv.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CliPlanningMode {
    /// Parse supplied arguments now and choose a root entry or mounted command.
    Parsed,
    /// `faber check --lower`: plan a single-command root entry without
    /// argumenta, since the argv is a runtime question.
    Check,
    /// Validate the descriptor at compile time, but parse argv in the emitted process.
    NativeProcess,
}

/// Selected command source and identity adjustments needed for the entry-side dispatch call.
struct CliDispatchPlan {
    /// Command's owning unit, not necessarily the package's entry unit.
    unit_path: PathBuf,
    /// Function name resolved in that unit's interner before package remapping.
    function: Symbol,
    /// Optional argument-record type translations; absent when no translation is needed.
    record_type_rewrite: Option<CliRecordTypeRewrite>,
}

/// Explicit source-to-target record type pairs; IDs are meaningful only in the planning arenas.
struct CliRecordTypeRewrite {
    /// Command-local source types paired with entry-local replacements; empty needs no rewrite.
    types: Vec<(TypeId, TypeId)>,
}

/// Borrowed option declaration plus its resolved binding spelling for record construction.
#[derive(Clone)]
struct PlannedCliOption<'a> {
    /// Original option declaration; its binding symbol belongs to the declaring unit's interner.
    option: &'a CliOption,
    /// Resolved field spelling, to be interned in the CLI record's owning arena.
    binding_name: String,
}

/// Borrowed positional operand plus its resolved binding spelling, kept in declaration order.
#[derive(Clone)]
struct PlannedCliOperand<'a> {
    /// Original operand declaration, including its scalar/rest cardinality and value type.
    operand: &'a CliOperand,
    /// Resolved field spelling, not a symbol that can be reused across arenas.
    binding_name: String,
}

/// Coherent link plan consumed by HIR rewriting and per-unit lowering.
///
/// Path-qualified keys refer to original analyses; synthetic values refer to the common package
/// namespace. Keep the source map, imported metadata, and allocation counter together.
struct PackageMirLinks {
    /// Namespace function-call rewrites, separate from const-member and method rewrites.
    calls: NamespaceCallTargets,
    /// Call-site-specific targets for concrete AIR and numeric-generic instances. Namespace calls
    /// share one import/member target until package planning resolves their
    /// concrete generic key; this map then gives each call its instance
    /// synthetic source identity and residual generic-arg policy.
    air_calls: HashMap<(PathBuf, Option<DefId>, HirId, DefId), air_specialize::PlannedInstanceCall>,
    /// Export spellings used to validate namespace member access during rewriting.
    namespaces: NamespaceExports,
    /// Unit-local sources mapped to package synthetic definitions.
    sources: SourceRewrites,
    /// Optional/default parameter metadata for each linked function source,
    /// keyed by the synthetic definition id assigned by the package linker.
    imported_function_params: HashMap<DefId, link::ImportedFunctionParams>,
    /// Next free synthetic def id; the library-lowering pass continues from
    /// here so auto-generated sub-companion sources cannot collide with the
    /// linker's allocations.
    next_synthetic: u32,
    /// Library modules linked into the package MIR program. Each is lowered
    /// alongside package units; its exported functions (including `@ radix
    /// backward` companions) are reachable through synthetic definition ids.
    libraries: Vec<LibraryLinkTarget>,
    /// Carried console provider units link as siblings for identity, but are library bodies for
    /// reachability: unused exports such as the byte reader must not reach the emitter.
    carried_console_libraries: HashSet<PathBuf>,
    /// Linked const data-member member references: `(caller path, import
    /// DefId, member name) → synthetic def id`. The entry rewrite turns a
    /// `Field(Path(namespace), member)` value reference into `Path(synthetic)`
    /// so the const materializes through the entry's top-level-const seam.
    data_member_targets: NamespaceDataMemberTargets,
    /// Const data members linked into the package MIR program (sibling units
    /// and linked libraries). Each carries its synthetic def id and the source
    /// const declaration; the entry lowering transplants the const value into
    /// the entry analysis before the entry lowers.
    data_members: Vec<DataMemberLink>,
    /// Library struct-method call targets keyed by caller unit path.
    method_targets: MethodCallTargets,
    /// Imported device routes joined to synthetic template sources. Provider identity and
    /// carried device contracts accompany instantiation; they are not reconstructed from names.
    imported_device_routes: Vec<(DefId, radix_mir_lower::lower::ImportedDeviceRoute)>,
}

/// One linked const data member. The linker allocates a synthetic def id in
/// the package-MIR range ([`PACKAGE_MIR_SYNTHETIC_DEF_BASE`] discipline); the
/// lowering pass transplants the const's value into the entry analysis so a
/// rewritten `Path(synthetic_def)` member reference materializes through the
/// existing top-level-const seam.
struct DataMemberLink {
    /// Synthetic def id for the const member (no HIR/function-range collision).
    synthetic: DefId,
    /// Source unit path declaring the const (sibling unit or library module).
    source_path: PathBuf,
    /// The const declaration, cloned from the source analysis (source-interner
    /// symbols and source-analysis type ids).
    konst: HirConst,
}

/// One library module lowered into the package MIR program.
struct LibraryLinkTarget {
    /// Library source file path; the `source_rewrites` key for this module.
    path: PathBuf,
    /// Binding used to load the analyzed program from the library cache.
    import: LibraryImportBinding,
}

impl FmirPackageImage {
    /// Resolve the stored selection, defaulting to auto only when no device section exists.
    ///
    /// Unknown wire selections return diagnostics because this route has no matching
    /// product backend. Representability in the format must not silently broaden execution
    /// support. Resolves the stored request only: an explicit route override bypasses this
    /// lookup, but not runner admission.
    fn route_selection(&self) -> Result<DeviceSelection, Vec<Diagnostic>> {
        let Some(device) = &self.device else {
            return Ok(DeviceSelection::Auto);
        };
        match &device.selection {
            FmirDeviceSelection::Auto => Ok(DeviceSelection::Auto),
            FmirDeviceSelection::Metal => Ok(DeviceSelection::Metal),
            FmirDeviceSelection::Cuda => Ok(DeviceSelection::Cuda),
            FmirDeviceSelection::Amd => Ok(DeviceSelection::Amd),
            FmirDeviceSelection::Unknown(id) => Err(vec![mir_diag(
                &self.diagnostic_path,
                format!(
                    "device section records unknown backend selection `{id}`; an explicit selection must name a compiled-in backend (never guessed, never silently remapped)"
                ),
            )]),
        }
    }
}

/// Compute standard 64-bit FNV-1a with wrapping multiplication over the exact input bytes.
///
/// Used for source-content identities and embedded-image fingerprints, not cryptographic
/// authentication or backend artifact integrity. Empty input returns the FNV offset basis.
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    const FNV1A64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV1A64_OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV1A64_PRIME);
    }
    hash
}

/// Format the byte hash as `fnv64:` followed by exactly sixteen lowercase hexadecimal digits.
///
/// Uses `fnv1a64`; no filesystem or encoding normalization is applied and collisions are possible.
#[must_use]
pub fn fnv64_hex(bytes: &[u8]) -> String {
    format!("fnv64:{:016x}", fnv1a64(bytes))
}

// Shared imports keep the carriers and their sibling implementation modules on one identity
// vocabulary. Public re-exports below expose the owning implementation's contract to consumers.
use cli_plan::{
    NominalImportContext, VariantRemaps, build_nominal_remap, build_variant_remap,
    command_cli_args_type, declared_nominal_defs, exported_nominal_names,
    import_semantic_type_with_nominal, intern_param_symbols, intern_record_field_symbols,
    parse_cli_arguments, plan_cli_package, planned_cli_operands, planned_cli_options,
    push_type_rewrite, record_shared_nominals, record_shared_variants, source_nominal_names,
};
use cli_values::{
    MissingOperandPolicy, cli_default_value, cli_operand_consumes_many, cli_operand_record_fields,
    cli_option_is_nullable, cli_option_value, cli_record_type, command_has_unsupported_options,
    command_in_unit, command_unit_id, has_unsupported_package_mir_operands,
    is_package_mir_supported_option, matching_cli_command, not_yet_cli_diagnostic,
    package_mir_cli_exit_code, plan_cli_command_records, push_cli_option_default_diagnostic,
};
use diag::{mir_error_diag, mir_issue_diag, mir_lowering_diag, mir_validation_diag};
use driver::with_prepared_package_mir;
use image::FmirValidationMetadata;
use link::{
    local_namespace_call_targets, rewrite_analysis_namespace_calls, rewrite_unit_namespace_calls,
};
use lower::lower_package_units;
#[cfg(test)]
use manifest::validate_package_mir_manifest;
use manifest::{
    package_artifact_dir, package_artifact_root, package_mir_manifest, write_package_image,
};
use remap::{remap_function_text_symbols, remap_optional_symbol, remap_program_text_symbols};
use requirements::collect_package_runtime_requirements;
use sources::{
    extend_unmapped_library_sources, rewrite_closure_environment_sources,
    rewrite_generic_param_sources, rewrite_program_sources, rewrite_templates_sources,
};

/// Package MIR diagnostic construction, implemented in `diag`.
pub use diag::mir_diag;
/// Metadata escaping/path display policy, implemented in `manifest`.
pub use manifest::{escape_toml_basic_string, relative_or_display};

/// The help text a command line asks of the entry's `@ cli` program, implemented in `driver`.
pub use driver::cli_help_request;
/// External-emitter package MIR preparation without arena merging.
pub use driver::prepare_external_mir_package;
/// CLI-checking interpreted probe used by `faber check --lower`.
pub use driver::with_check_lowered_package_mir;
pub use driver::with_check_lowered_package_mir_from_graph;
pub use driver::with_check_lowered_package_mir_qualified;
/// Interpreted-consumer probe with linked library bodies, implemented in `driver`.
pub use driver::with_interpreted_lowered_package_mir;
/// [`with_interpreted_lowered_package_mir`] that also lends the entry's native `--help` text.
pub use driver::with_interpreted_lowered_package_mir_and_native_help;
/// [`with_interpreted_lowered_package_mir_and_native_help`] with an optional plain-host local MIR
/// cache context.
pub use driver::with_interpreted_lowered_package_mir_and_native_help_with_host_mir_cache;
/// [`with_interpreted_lowered_package_mir`] with package-analysis and MIR-preparation timings.
pub use driver::with_interpreted_lowered_package_mir_with_timing;
/// Timed interpreted-consumer probe that also lends retained analysis diagnostics.
pub use driver::with_interpreted_lowered_package_mir_with_timing_and_retained;
/// [`with_linked_test_package_mir`] with the whole lowered unit (device
/// session test routes).
pub use driver::with_linked_test_package_lowered_mir;
/// Link an already-analyzed package's explicit test roots into one validated
/// MIR program and hand back the original-test identity map.
pub use driver::with_linked_test_package_mir;
/// External-target package probe, implemented in `driver`; library calls remain provider-backed.
#[allow(unused_imports)] // external backend harnesses consume the public package-MIR callback.
pub use driver::with_lowered_package_mir;
/// Native-process linked package MIR probe that always plans runtime CLI dispatch and lends `--help`.
pub use driver::with_native_lowered_package_mir_and_help;
/// Direct statement-call normalization and revalidation, forwarded to `mir_canonicalize`.
pub use lower::canonicalize_direct_definition_callees;
pub use lower::{
    ExternalMirLink, ExternalMirNominal, ExternalMirPackage, ExternalMirProvider, ExternalMirUnit,
};

/// Translate concrete imported-device registrations from a lowered package to admission facts.
///
/// Preserves registration order and source/function IDs; no registrations yields an empty vector.
/// IDs must already belong to the linked program. This projection does not merge local roles or
/// check backend capabilities.
///
/// This is the package-path exposure of the registration carrier — the same
/// translation the radix-module driver performs for its text-target handoff.
/// Consumers merge these facts with a local entry-role map through
/// [`radix_mir::device::merge_imported_entry_roles`]: a public, composable
/// Kernel route admits its concrete instances as launch entries; private
/// helpers and Fragment roles stay composition-only. Role and launch facts
/// come from the registration's carried v2 contract, never from symbol
/// spelling, emitted text, or a second ambient cache.
#[must_use]
pub fn imported_entry_facts(
    lowered: &LoweredMirUnit<'_>,
) -> Vec<radix_mir::device::MirImportedEntryFact> {
    lowered
        .imported_device_registrations
        .iter()
        .map(|registration| {
            use radix_mir::MirDeviceRole;
            use radix_mir::device::MirImportedEntryFact;
            use radix_module::file_interface::{InterfaceDeviceRole, InterfaceDeviceVisibility};
            let contract = &registration.route.contract;
            let role = MirDeviceRole::Kernel;
            MirImportedEntryFact {
                source: registration.key.source,
                function: registration.function,
                role,
                launchable: contract.role == InterfaceDeviceRole::Kernel
                    && contract.visibility == InterfaceDeviceVisibility::Public
                    && contract.is_composable(),
            }
        })
        .collect()
}

/// Source-backed artifact and check APIs, implemented in `routes`.
pub use routes::{build_package_mir_artifact, check_package_scena_route};
/// Interpreted CLI binding callback, implemented in `routes`.
pub use routes::{
    with_interpreted_bound_package_mir, with_interpreted_bound_package_mir_with_timing,
    with_prepared_host_package_mir_with_timing,
};

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
pub(crate) mod clif_harness_test;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
mod console_pipeline_test;

#[cfg(test)]
#[path = "mir_test.rs"]
mod tests;

#[cfg(test)]
#[path = "nominal_test.rs"]
mod nominal_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "reachability_test.rs"]
mod reachability_tests;
#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "transitive_generic_reach_test.rs"]
mod transitive_generic_reach_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "lane_test.rs"]
mod lane_tests;

#[cfg(test)]
#[path = "mixed_shape_link_test.rs"]
mod mixed_shape_link_tests;

#[cfg(test)]
#[path = "applied_size_field_link_test.rs"]
mod applied_size_field_link_tests;
#[cfg(test)]
#[path = "large_bank_link_test.rs"]
mod large_bank_link_tests;

#[cfg(test)]
#[path = "builtin_fault_console_link_test.rs"]
mod builtin_fault_console_link_tests;
#[cfg(test)]
#[path = "deprecated_console_test_link_test.rs"]
mod deprecated_console_test_link_tests;

#[cfg(test)]
#[path = "generic_field_argument_link_test.rs"]
mod generic_field_argument_link_tests;

#[cfg(test)]
#[path = "generic_indexed_argument_link_test.rs"]
mod generic_indexed_argument_link_tests;

#[cfg(test)]
#[path = "local_module_device_metadata_test.rs"]
mod local_module_device_metadata_tests;

#[cfg(test)]
#[path = "imported_grouped_reduction_link_test.rs"]
mod imported_grouped_reduction_link_tests;

#[cfg(test)]
#[path = "helper_order_device_test.rs"]
mod helper_order_device_tests;

#[cfg(test)]
#[path = "generic_helper_composition_test.rs"]
mod generic_helper_composition_tests;

#[cfg(test)]
#[path = "sibling_generic_device_entry_test.rs"]
mod sibling_generic_device_entry_tests;

#[cfg(test)]
#[path = "generic_device_link_test.rs"]
mod generic_device_link_tests;

#[cfg(test)]
#[path = "generic_kernel_backward_test.rs"]
mod generic_kernel_backward_tests;

#[cfg(test)]
#[path = "kernel_import_calls_test.rs"]
mod kernel_import_calls_tests;

#[cfg(test)]
#[path = "consumer_device_composition_test.rs"]
mod consumer_device_composition_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "method_call_mir_test.rs"]
mod method_call_mir_tests;

#[cfg(test)]
#[path = "indexed_scatter_link_test.rs"]
mod indexed_scatter_link_tests;
#[cfg(test)]
#[path = "monomorphized_field_assign_link_test.rs"]
mod monomorphized_field_assign_link_tests;

#[cfg(test)]
#[path = "namespace_type_arg_link_test.rs"]
mod namespace_type_arg_link_tests;

#[cfg(test)]
#[path = "contract_bound_link_test.rs"]
mod contract_bound_link_tests;

#[cfg(test)]
#[path = "imported_failable_call_test.rs"]
mod imported_failable_call_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "imported_function_value_test.rs"]
mod imported_function_value_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "imported_optional_default_test.rs"]
mod imported_optional_default_tests;

#[cfg(test)]
#[path = "generic_size_forwarding_test.rs"]
mod generic_size_forwarding_tests;

#[cfg(test)]
#[path = "conversion_policy_link_test.rs"]
mod conversion_policy_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "structured_point_conformance_test.rs"]
mod structured_point_conformance_tests;

#[cfg(test)]
#[path = "ordering_import_link_test.rs"]
mod ordering_import_link_tests;

#[cfg(test)]
#[path = "monomorphization_budget_test.rs"]
mod monomorphization_budget_tests;

#[cfg(test)]
#[path = "muon_scalar_sqrt_test.rs"]
mod muon_scalar_sqrt_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "generic_pin_link_test.rs"]
mod generic_pin_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "mut_param_link_test.rs"]
mod mut_param_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "tensor_edge_policy_link_test.rs"]
mod tensor_edge_policy_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "const_member_lane_test.rs"]
mod const_member_lane_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "closure_env_link_test.rs"]
mod closure_env_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "library_option_chain_method_test.rs"]
mod library_option_chain_method_tests;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "mir_section_cache_test.rs"]
mod mir_section_cache_tests;

#[cfg(test)]
#[path = "captured_runtime_size_test.rs"]
mod captured_runtime_size_tests;

#[cfg(test)]
#[path = "display_tokens_link_test.rs"]
mod display_tokens_link_tests;
#[cfg(test)]
#[path = "private_helper_link_test.rs"]
mod private_helper_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "routes_test.rs"]
mod routes_tests;

#[cfg(test)]
#[path = "device_matrix_test.rs"]
mod device_matrix_tests;

#[cfg(test)]
#[path = "lowering_symbol_remap_test.rs"]
mod lowering_symbol_remap_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "praefixum_clone_link_test.rs"]
mod praefixum_clone_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "const_index_link_test.rs"]
mod const_index_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "csv_link_test.rs"]
mod csv_link_tests;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "package_json_link_test.rs"]
mod package_json_link_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "release_smoke_consumer_test.rs"]
mod release_smoke_consumer_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "deque_link_test.rs"]
mod deque_link_tests;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "nested_tensor_methods_cpu_jit_test.rs"]
mod nested_tensor_methods_cpu_jit_tests;

#[cfg(test)]
#[path = "metal_coordinate_gate_test.rs"]
mod metal_coordinate_gate_tests;

#[cfg(test)]
#[path = "record_carried_training_test.rs"]
mod record_carried_training_tests;

#[cfg(test)]
mod resident_carried_step_test;

#[cfg(test)]
mod transitive_size_factory_test;
