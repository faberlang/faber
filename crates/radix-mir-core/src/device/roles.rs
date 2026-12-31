//! Device composition roles, launch-entry selection, and explicit per-function facts.
//!
//! HIR annotations supply definition-keyed roles; lowering and package linking supply metadata
//! keyed by MIR function IDs, including source-less helpers. These IDs must belong to the same
//! program and its companion tables. `MirDeviceContext` joins the two namespaces, with explicit
//! function metadata taking precedence when attached. It does not validate bodies or layouts; the
//! shared gate in `safe` and the composition checks in `fragments` own those obligations.
//!
//! Composition includes private kernels and composition fragments. Entry selection removes private
//! kernels but retains fragment roles for survivor checks; a fragment is not a compute launch
//! entry. Imported launch facts are checked against the merged program before their template
//! sources are admitted. Annotation conflicts produce no role, while imported fact conflicts return
//! structured errors. No operation checks agreement among a metadata row's role, stage, visibility,
//! origin, and the body's own stage field; the producer must supply coherent facts. All operations
//! are in memory, with no diagnostic emission, file access, or tool execution. Callers render
//! errors and pass the resulting context to consumers.

use crate::{
    MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility, MirKernelShaderStage,
    MirLocalId, MirProgram, MirSyntheticFunctionIdentity,
};
use handroll::FxHashMap;

/// Kernel safety tier defined by HIR and carried unchanged as an effective MIR fact.
pub use radix_hir::KernelTier;
use radix_hir::{DefId, HirFunction, HirItemKind, HirModule};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::NumericWidth;
use serde::{Deserialize, Serialize};

/// Execution form of a selected thread region.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirThreadRegionMode {
    /// One logical invocation per element.
    #[default]
    Lane,
    /// One workgroup per outer coordinate.
    Group,
    /// One invocation per tuple of the explicit whole-head product in the MIR guard.
    LaneProduct,
}

/// Explicit device facts for a source-derived or source-less function.
///
/// Consumers must use this carrier instead of inferring private status from a
/// missing source definition, a generated name, or the compute stage alone. The parent ID in
/// `identity` uses the program's function-ID namespace; `lane_domain_local`, when present, uses the
/// local-ID namespace of the function keyed by this row. This plain carrier does not check parent
/// body existence, agreement between its fields, or agreement with the body's shader-stage field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirDeviceFunctionMetadata {
    /// Parent-function ID and ordinal distinguishing this function's lowering identity.
    /// Source-derived rows currently use their own function ID with ordinal zero.
    pub identity: MirSyntheticFunctionIdentity,
    /// Composition role; launch admission additionally depends on `visibility`.
    pub role: MirDeviceRole,
    /// Explicit shader stage, independent of the composition role.
    pub shader_stage: MirKernelShaderStage,
    /// Public launch-surface marker or private helper posture.
    pub visibility: MirFunctionVisibility,
    /// Lowering provenance: a source body, synthetic kernel closure, or inferred helper/entry
    /// variant. This records how the body was obtained, not whether it is launchable.
    pub origin: MirFunctionOrigin,
    /// The exact tensor local used as the source of a top-level lane-form region. `None` for
    /// functions without a lane-form source or when the source is not a local place that can
    /// resolve to an ABI resource. A shift view (`src.shift(s).limes<via P>()`) carries no storage of
    /// its own, so a region over one records the view's base parameter.
    pub lane_domain_local: Option<MirLocalId>,
    /// Named tensor field on `lane_domain_local` when the lane domain is a class field
    /// (`for from view.dst at [i] thread lane`); `None` for whole-tensor parameters.
    #[serde(default)]
    pub lane_domain_field: Option<Symbol>,
    /// Authored region mode; functions without a selected region use lane mode.
    #[serde(default)]
    pub lane_region_mode: MirThreadRegionMode,
    /// Number of source axes bound by an authored group region.
    #[serde(default)]
    pub group_outer_axes: Option<u8>,
    /// Backends whose carried semantic requirement rows refuse this body. Empty means no recorded
    /// refusal, not proof of target-specific emit support. Lowering also leaves this empty for a
    /// source-less function whose parent is not a kernel.
    pub refused_backends: MirRefusedBackends,
    /// The first width-capability refusal behind `refused_backends`, when any
    /// refused row refused over a numeric width. `None` when no row refuses or
    /// every refusal was about something else (recursion, a callee, an
    /// intermediate range). This detail lets consumers name the width and its
    /// source location instead of a bare per-target refusal; it does not add a
    /// refusal, and its width never narrows on any target.
    pub width_refusal: Option<MirKernelWidthRefusal>,
    /// Effective safety tier after semantic analysis applies the safe switch. Emitters use this
    /// fact for math and index checks. Source-less synthetic kernels currently carry
    /// [`KernelTier::Default`]; this module does not recompute the tier.
    pub tier: KernelTier,
    /// Optional synthetic host function executing top-of-kernel launch-uniform `assert`/`require`
    /// checks on the host before device dispatch, absent when no pre-launch guard was extracted.
    /// `serde(default)` keeps older text layouts decoding; the field is never skipped on encode
    /// because the postcard binary wire is positional and reads every declared field.
    #[serde(default)]
    pub prelaunch: Option<MirFunctionId>,
    /// Optional ASCII symbol suffix from `@ faber kernel { suffix = "..." }`,
    /// appended to the compiler entry name (`k{id}_{suffix}`) when lowering to KIR.
    /// `serde(default)` keeps older text layouts decoding; the field is never
    /// skipped on encode because the postcard binary wire is positional.
    #[serde(default)]
    pub symbol_suffix: Option<Symbol>,
    /// Lowest parameter ordinal where compiler-owned hidden size carrier formals
    /// begin, or `None` when the function carries no hidden size carriers.
    /// `serde(default)` keeps older text layouts decoding; the field is never
    /// skipped on encode because the postcard binary wire is positional.
    #[serde(default)]
    pub hidden_size_start: Option<u32>,
}

/// A portable device backend that has a per-target kernel requirement row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirDeviceBackend {
    /// AMD device requirement row; not a claim that an emitter is compiled in.
    Amd,
    /// Metal device requirement row; not a claim that an emitter is compiled in.
    Metal,
    /// WGSL device requirement row; not a claim that an emitter is compiled in.
    Wgsl,
}

impl MirDeviceBackend {
    /// Private bit encoding shared by insertion and membership tests.
    const fn bit(self) -> u8 {
        match self {
            Self::Amd => 1,
            Self::Metal => 2,
            Self::Wgsl => 4,
        }
    }
}

/// One width-capability refusal copied from a semantic requirement row.
///
/// The span addresses the module's entry-source bytes exactly as the semantic
/// report recorded them; consumers that render a line number must translate
/// with the same frontmatter-body offset they use for other MIR spans. The
/// width marker is the Faber spelling (`f64`, `u64`, `d64`, …). This carrier
/// names a refusal; it never substitutes one, and no field of it licenses a
/// backend to narrow the width instead of refusing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirKernelWidthRefusal {
    /// Where the refused width is needed, from the semantic requirement row.
    pub span: Span,
    /// The width no lane of the refusing target carries.
    pub width: NumericWidth,
}

/// A set of [`MirDeviceBackend`]s with recorded semantic refusals for a kernel.
///
/// The default is empty. Serialization uses a byte with bits 0, 1, and 2 for AMD, Metal, and WGSL;
/// decoding rejects any other bit. An absent refusal is not an admission or availability proof.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct MirRefusedBackends(u8);

impl TryFrom<u8> for MirRefusedBackends {
    /// Failure returned when decoding a byte with an unknown backend bit.
    type Error = &'static str;

    /// Decode the portable bit set without discarding unknown bits.
    ///
    /// # Errors
    ///
    /// Returns `"unknown refused backend bits"` when any bit above bit 2 is set.
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        if value & !7 == 0 {
            Ok(Self(value))
        } else {
            Err("unknown refused backend bits")
        }
    }
}

impl From<MirRefusedBackends> for u8 {
    /// Encode exactly the known refusal bits, with no target-availability lookup.
    fn from(value: MirRefusedBackends) -> Self {
        value.0
    }
}

impl MirRefusedBackends {
    /// Return this set with `backend` added, preserving other refusals.
    /// Repeated insertion is harmless.
    #[must_use]
    pub const fn with(self, backend: MirDeviceBackend) -> Self {
        Self(self.0 | backend.bit())
    }

    /// Whether `backend` refuses the function.
    #[must_use]
    pub const fn refuses(self, backend: MirDeviceBackend) -> bool {
        self.0 & backend.bit() != 0
    }
}

/// Return the keys of `metadata` whose rows record a refusal by `backend`, sorted by function ID.
///
/// An empty vector means no recorded refusal. This does not check whether each key has a body in a
/// program, nor does it run target-specific admission checks.
#[must_use]
pub fn functions_refused_by(
    metadata: &MirDeviceFunctionMetadataMap,
    backend: MirDeviceBackend,
) -> Vec<MirFunctionId> {
    let mut refused: Vec<MirFunctionId> = metadata
        .iter()
        .filter(|(_, row)| row.refused_backends.refuses(backend))
        .map(|(id, _)| *id)
        .collect();
    refused.sort();
    refused
}

impl MirDeviceFunctionMetadata {
    /// Select the visibility-filtered role used by entry consumers.
    ///
    /// A public kernel returns `Some(Kernel)`, a private kernel returns `None`, and a fragment
    /// returns `Some(Fragment)` regardless of visibility so survivor checks retain it. Thus `Some`
    /// alone is not a launchability test; only `Some(Kernel)` denotes a compute entry.
    #[must_use]
    pub fn entry_role(&self) -> Option<MirDeviceRole> {
        device_entry_role_for_visibility(
            self.role,
            self.visibility == MirFunctionVisibility::Public,
        )
    }
}

/// Explicit function facts keyed by IDs from one MIR program.
///
/// Missing rows mean no explicit metadata, not necessarily a host function: definition-keyed roles
/// can still classify source-derived functions. Keep this table remapped with the program.
pub type MirDeviceFunctionMetadataMap = FxHashMap<MirFunctionId, MirDeviceFunctionMetadata>;

/// The `@ publica`/`@ public` annotation family: the launch-surface gate.
const PUBLICA_FAMILY: &str = "publica";

/// Compute-composition posture, not a graphics stage or proof of launch admission.
///
/// Private kernels still have a role so composition and survivor checks see them. No role (`None`
/// at lookup sites) means no fact was selected or carried, not proof that the body is host-only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirDeviceRole {
    /// Compute body, including private helpers; visibility determines launch admission.
    Kernel,
    /// Compiler-synthesized composition helper, not the graphics fragment shader stage.
    Fragment,
}

/// Role lookup context for a program and its originating or merged definitions.
///
/// Default is empty. Definition roles can be queried before attachment, and metadata can classify
/// source-less bodies. Attachment caches roles by function ID but does not clear old entries;
/// construct a fresh context when IDs or the program change. No constructor validates bodies.
// The prefixes distinguish function-ID caches from the definition-ID role table.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Default)]
pub struct MirDeviceContext {
    /// Attached role cache; consulted before metadata or source-definition fallback.
    pub(super) by_function_id: FxHashMap<MirFunctionId, MirDeviceRole>,
    /// Declared composition roles or visibility-filtered entry roles, as selected by the caller.
    pub(super) by_def_id: FxHashMap<DefId, MirDeviceRole>,
    /// Explicit facts, including functions without a source definition.
    pub(super) by_function_metadata: MirDeviceFunctionMetadataMap,
}

impl MirDeviceContext {
    /// Consume explicit function-ID roles directly without definition or metadata tables.
    #[must_use]
    pub fn from_function_roles(roles_by_function: FxHashMap<MirFunctionId, MirDeviceRole>) -> Self {
        Self {
            by_function_id: roles_by_function,
            ..Self::default()
        }
    }

    /// Consume definition roles without attaching a program or supplying explicit metadata. Empty
    /// input yields an empty context; source-derived functions still resolve by definition.
    #[must_use]
    pub fn from_hir_roles(roles_by_def: FxHashMap<DefId, MirDeviceRole>) -> Self {
        Self {
            by_def_id: roles_by_def,
            ..Self::default()
        }
    }

    /// Consume definition roles and clone explicit facts without attaching a program.
    ///
    /// Metadata keys must use the eventual program's function-ID namespace. Rows are copied without
    /// checking body existence; unlike attachment, this constructor retains all rows.
    #[must_use]
    pub fn from_hir_roles_with_metadata(
        roles_by_def: FxHashMap<DefId, MirDeviceRole>,
        metadata: &MirDeviceFunctionMetadataMap,
    ) -> Self {
        let mut context = Self::from_hir_roles(roles_by_def);
        context.by_function_metadata.clone_from(metadata);
        context
    }

    /// Cache source-derived roles, then override them with matching explicit metadata roles.
    ///
    /// Only functions in `program` are visited, but existing cache and metadata entries are not
    /// cleared. Metadata supplies its full `role`, not its visibility-filtered `entry_role`: a
    /// private kernel row overrides even a launch-only definition map. Use a fresh context for a
    /// different program or after changing role tables.
    pub fn attach_program(&mut self, program: &MirProgram) {
        for function in &program.functions {
            if let Some(def_id) = function.source
                && let Some(role) = self.by_def_id.get(&def_id).copied()
            {
                self.by_function_id.insert(function.id, role);
            }
            if let Some(metadata) = self.by_function_metadata.get(&function.id).copied() {
                self.by_function_id.insert(function.id, metadata.role);
            }
        }
    }

    /// Attach explicit function facts after source-based roles.
    ///
    /// Copy new rows only for bodies present in `program`, then apply [`Self::attach_program`].
    /// Existing rows and cached roles are retained, even for IDs absent from `program`; this is an
    /// incremental attachment operation, not a consistency check of the entire context.
    pub fn attach_program_with_metadata(
        &mut self,
        program: &MirProgram,
        metadata: &MirDeviceFunctionMetadataMap,
    ) {
        for function in &program.functions {
            if let Some(facts) = metadata.get(&function.id).copied() {
                self.by_function_metadata.insert(function.id, facts);
            }
        }
        self.attach_program(program);
    }

    /// Resolve a role from the attached cache, explicit metadata, then the source definition.
    /// `None` means none of those tables supplies a role. Body existence and launchability are not
    /// checked, and `function` must use the context's function and definition ID namespaces.
    #[must_use]
    pub fn role_for_function(&self, function: &MirFunction) -> Option<MirDeviceRole> {
        self.by_function_id
            .get(&function.id)
            .copied()
            .or_else(|| {
                self.by_function_metadata
                    .get(&function.id)
                    .map(|metadata| metadata.role)
            })
            .or_else(|| function.source.and_then(|def_id| self.role_for_def(def_id)))
    }

    /// Copy explicit facts for this function ID; `None` means no metadata row. No fallback is
    /// synthesized from a source definition or the function's shader stage.
    #[must_use]
    pub fn metadata_for_function(
        &self,
        function: &MirFunction,
    ) -> Option<MirDeviceFunctionMetadata> {
        self.by_function_metadata.get(&function.id).copied()
    }

    /// Look up a declared definition role; `None` means no row, including filtered-out entries.
    /// This does not consult attached function metadata.
    #[must_use]
    pub fn role_for_def(&self, def_id: DefId) -> Option<MirDeviceRole> {
        self.by_def_id.get(&def_id).copied()
    }

    /// Borrow the definition-role table for consumers taking roles rather than a context. Explicit
    /// function metadata is not represented in this view.
    #[must_use]
    pub fn roles_by_def(&self) -> &FxHashMap<DefId, MirDeviceRole> {
        &self.by_def_id
    }

    /// This context with no role for any of `functions`: their explicit function facts are dropped,
    /// and so is the declared role of their source definitions. A backend whose own emitter is the
    /// fail-closed authority for those functions (a lane emitter) gates the rest of the program
    /// through the shared classifier with this context.
    ///
    /// Removing a source definition also removes fallback roles for other instances of that
    /// definition; their independent cached roles or metadata, if present, remain unchanged. An
    /// empty slice returns an equivalent clone without modifying this context.
    #[must_use]
    pub fn without_functions(&self, functions: &[&MirFunction]) -> Self {
        let mut context = self.clone();
        for function in functions {
            context.by_function_id.remove(&function.id);
            context.by_function_metadata.remove(&function.id);
            if let Some(def_id) = function.source {
                context.by_def_id.remove(&def_id);
            }
        }
        context
    }

    /// Whether any role or metadata table has entries, including definitions without bodies. This
    /// does not prove that the attached program contains a device function or launch entry.
    #[must_use]
    pub fn has_roles(&self) -> bool {
        !self.by_function_id.is_empty()
            || !self.by_def_id.is_empty()
            || !self.by_function_metadata.is_empty()
    }
}

/// Collect composition roles from top-level HIR functions and struct methods.
///
/// Private kernels and source fragment functions are included. Nested bodies and other item kinds
/// are not traversed. Semantic analysis owns annotation validity.
#[must_use]
pub fn device_roles_from_hir(hir: &HirModule) -> FxHashMap<DefId, MirDeviceRole> {
    let mut roles_by_def = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                if let Some(role) = device_role_for_hir_function(func) {
                    roles_by_def.insert(item.def_id, role);
                }
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if let Some(role) = device_role_for_hir_function(&method.func) {
                        roles_by_def.insert(method.def_id, role);
                    }
                }
            }
            _ => {}
        }
    }
    roles_by_def
}

/// Read a function's device role without considering visibility.
///
/// `None` means no device role. This helper emits no diagnostic.
#[must_use]
pub fn device_role_for_hir_function(func: &HirFunction) -> Option<MirDeviceRole> {
    func.is_kernel.then_some(MirDeviceRole::Kernel)
}

/// Whether a device function carries the launch-surface marker `@ publica` (or the reader-locale
/// spelling `@ public`).
///
/// Annotations must use the matching interner and canonical family symbols. This checks only the
/// marker's presence, not a kernel role, annotation arguments, or body lowerability. Combine it
/// with role selection before treating a function as a compute launch entry.
///
/// # Panics
///
/// Panics if an inspected annotation family symbol is outside `interner`. A symbol from a different
/// interner can also silently resolve to the wrong family, so numeric range alone is insufficient.
#[must_use]
pub fn is_public_entry(annotations: &[radix_hir::HirAnnotation], interner: &Interner) -> bool {
    annotations
        .iter()
        .any(|annotation| interner.resolve(annotation.family) == PUBLICA_FAMILY)
}

/// Launchability-aware device roles: only public, non-fragment kernels are classified as
/// launchable `Kernel` entries. Private kernels produce no entry row. Fragments remain internal to
/// composition and are never selected as HIR launch entries.
///
/// Traverses the same top-level functions and struct methods as [`device_roles_from_hir`]. The
/// interner must match the HIR annotations. Empty output means no selected kernel role, not proof
/// that annotation checking succeeded.
///
/// # Panics
///
/// Panics if a selected function's annotation family symbol is outside the supplied interner;
/// see [`is_public_entry`]. The interner must originate with this HIR module.
#[must_use]
pub fn device_entry_roles_from_hir(
    hir: &HirModule,
    interner: &Interner,
) -> FxHashMap<DefId, MirDeviceRole> {
    let mut roles_by_def = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                if let Some(role) =
                    device_entry_role_for_hir_function(func, &item.annotations, interner)
                {
                    roles_by_def.insert(item.def_id, role);
                }
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if let Some(role) = device_entry_role_for_hir_function(
                        &method.func,
                        &method.annotations,
                        interner,
                    ) {
                        roles_by_def.insert(method.def_id, role);
                    }
                }
            }
            _ => {}
        }
    }
    roles_by_def
}

/// Filter private kernels; HIR fragments stay in the composition role path, not launch entries.
#[must_use]
fn device_entry_role_for_visibility(role: MirDeviceRole, public: bool) -> Option<MirDeviceRole> {
    match (role, public) {
        // The entry gate: a compute kernel is launchable only when public.
        (MirDeviceRole::Kernel, true) => Some(MirDeviceRole::Kernel),
        // Fragments keep their role unchanged; they are never launchable compute entries and the
        // survivor scan still needs the role.
        (MirDeviceRole::Fragment, _) => Some(MirDeviceRole::Fragment),
        // Private compute kernels are helpers: no launch role.
        (MirDeviceRole::Kernel, false) => None,
    }
}

/// Apply the kernel visibility filter before selecting public launch entries.
#[must_use]
fn device_entry_role_for_hir_function(
    func: &HirFunction,
    annotations: &[radix_hir::HirAnnotation],
    interner: &Interner,
) -> Option<MirDeviceRole> {
    device_role_for_hir_function(func).and_then(|role| {
        device_entry_role_for_visibility(role, is_public_entry(annotations, interner))
    })
}

/// One concrete imported device instance's carried role and launch admission.
///
/// Package lowering translates its `ImportedDeviceRegistration` and `InterfaceDeviceContract` into
/// this row. The producer must derive launchability from a public, composable kernel route, not
/// names or emitted text. [`merge_imported_entry_roles`] checks admitted instances against the
/// merged program; it cannot reconstruct or verify the original interface contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirImportedEntryFact {
    /// Merged synthetic template source the instance was instantiated from
    /// (`MirMonomorphizationKey::source`).
    pub source: DefId,
    /// Concrete instance function in the merged program.
    pub function: MirFunctionId,
    /// Composition role carried by the imported route contract.
    pub role: MirDeviceRole,
    /// Contract launch admission: public Kernel route with a usable body.
    pub launchable: bool,
}

/// Failures to reconcile an admitted imported entry with the merged program or local roles.
/// Non-launchable facts are ignored by [`merge_imported_entry_roles`] and do not produce errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirImportedEntryError {
    /// The registration's concrete instance is absent from the merged program (or keyed to a
    /// different template source) — an unresolved instance, never a silent admission.
    InstanceUnresolved {
        /// Expected template definition in the merged definition-ID namespace.
        source: DefId,
        /// Concrete function ID missing from the program or paired with another source.
        function: MirFunctionId,
    },
    /// The local declaration table and the imported contract disagree on the role for one source;
    /// the carrier is inconsistent, not ambiguous.
    RoleConflict {
        /// Merged template definition with incompatible roles.
        source: DefId,
        /// Role already recorded in the caller's local entry-role table.
        local: MirDeviceRole,
        /// Imported role that attempted admission; currently always `Kernel`.
        imported: MirDeviceRole,
    },
}

/// Stable diagnostic `issue` for an imported concrete function/source pair not found in the
/// program.
pub const IMPORTED_DEVICE_INSTANCE_UNRESOLVED: &str = "imported_device_instance_unresolved";
/// Stable identity for a local/imported role disagreement on one source.
pub const IMPORTED_DEVICE_ENTRY_ROLE_CONFLICT: &str = "imported_device_entry_role_conflict";

impl MirImportedEntryError {
    /// Stable machine-readable identity for the driver's `issue` arg.
    #[must_use]
    pub fn issue(&self) -> &'static str {
        match self {
            Self::InstanceUnresolved { .. } => IMPORTED_DEVICE_INSTANCE_UNRESOLVED,
            Self::RoleConflict { .. } => IMPORTED_DEVICE_ENTRY_ROLE_CONFLICT,
        }
    }

    /// Format a human-facing description with the relevant IDs and roles. Callers own diagnostic
    /// rendering and source location; use [`Self::issue`] for matching.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::InstanceUnresolved { source, function } => format!(
                "imported device registration f{} (def#{}) has no concrete instance in the merged program",
                function.0, source.0
            ),
            Self::RoleConflict {
                source,
                local,
                imported,
            } => format!(
                "imported device registration def#{} conflicts with the local {:?} role (imported {:?})",
                source.0, local, imported
            ),
        }
    }
}

/// Merge imported launchable kernel template sources into a consumed local entry-role map.
///
/// Only launchable Kernel facts admit their template source as a `Kernel` entry — one `DefId` per
/// route, so every concrete instance of a public Kernel template attaches through
/// `MirDeviceContext::attach_program`. Private imported helpers and Fragment-role registrations
/// produce no launch row (composition availability is decided earlier, from the full role map, and
/// is unchanged here). Existing local rows pass through unchanged unless they conflict with an
/// admitted imported role. An empty fact slice returns the input map. IDs in all three inputs must
/// already use the merged program's namespaces. The function checks identity pairs and roles, not
/// body validity or the truth of the producer's launchable flag.
///
/// # Errors
///
/// Fails closed with [`MirImportedEntryError`] when a launchable fact's concrete instance is not
/// present in `program` (unresolved instance) or a local role already disagrees for the same
/// source. Returns the first error in fact order; the partially extended map is not returned.
/// Non-launchable and non-kernel facts are skipped before either check, even if their function is
/// absent.
// Match the context's concrete map type so callers can transfer the table without conversion.
#[allow(clippy::implicit_hasher)]
pub fn merge_imported_entry_roles(
    mut roles_by_def: FxHashMap<DefId, MirDeviceRole>,
    facts: &[MirImportedEntryFact],
    program: &MirProgram,
) -> Result<FxHashMap<DefId, MirDeviceRole>, MirImportedEntryError> {
    for fact in facts {
        // Check both carried admission and role: even a fragment mislabeled launchable cannot
        // create a compute entry. For kernels, the producer owns the truth of launchable.
        if !fact.launchable || fact.role != MirDeviceRole::Kernel {
            continue;
        }
        if !program
            .functions
            .iter()
            .any(|function| function.id == fact.function && function.source == Some(fact.source))
        {
            return Err(MirImportedEntryError::InstanceUnresolved {
                source: fact.source,
                function: fact.function,
            });
        }
        if let Some(local) = roles_by_def.get(&fact.source)
            && *local != MirDeviceRole::Kernel
        {
            return Err(MirImportedEntryError::RoleConflict {
                source: fact.source,
                local: *local,
                imported: fact.role,
            });
        }
        roles_by_def.insert(fact.source, MirDeviceRole::Kernel);
    }
    Ok(roles_by_def)
}
