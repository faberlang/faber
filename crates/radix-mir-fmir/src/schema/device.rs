//! Device image carriers: program semantics, execution requests, and artifact packets.
//!
//! `FmirDeviceSection` is the optional device sibling in both FMIR formats. The typed
//! program carries backend-neutral semantics; selection, payloads, entrypoint maps,
//! reflection, and declared host values are separate facts. Canonical program identity
//! excludes those artifact/run-data fields; content and packet digests identify each
//! artifact independently. MIR function IDs in reflection belong to the matching
//! program, not a global or name-derived namespace.
//!
//! These public structs can be constructed unchecked. Serde rejects unknown struct
//! keys where `deny_unknown_fields` is present, but deserialization alone is not
//! admission. `admit` checks versions, wire semantics, compatibility, digests, and
//! selection before codecs return device-bearing images. The static executor/layout
//! session fields below are distinct from the standalone runtime/semantic v2 carriers;
//! a version predicate checks only a number, not payload validity.
//!
//! Constructors copy/project data without I/O or diagnostics. Hash helpers compute
//! identities but do not install them or authenticate a producer; encoding checks
//! return `DevicePayloadEncodingError`. Canonical hashing lives in `hash`, wire nodes
//! in `wire`/`executor_plan`, and package reconstruction in `radix-program::mir::image`.
//! Host allocation, materialization, capability checks, and launch happen elsewhere.

use serde::{Deserialize, Serialize};

use super::distributed::FmirDistributedExecutionSection;
use super::executor_plan::{WireExecutorPlan, WireExecutorPlanV2};
use super::wire::{
    WireDeviceProgram, WireInvocationMode, WireKvCacheLayout, WireKvCacheSemanticV2,
    WireSessionInput, WireSessionObservationCadence,
};

/// Version of previously serialized static executor selections.
///
/// Legacy static admission uses this value. The ordinary device-section gate instead
/// requires [`EXECUTOR_PLAN_SECTION_VERSION`], even for its static `plans` shape.
pub const LEGACY_EXECUTOR_PLAN_SECTION_VERSION: u32 = 1;

/// Current executor-section version checked by ordinary device admission.
///
/// Also used by the separate runtime-binding v2 carrier. Sharing this value does
/// not make the static and runtime field shapes interchangeable; each needs its own
/// admission path, independently of the nested device-program version.
pub const EXECUTOR_PLAN_SECTION_VERSION: u32 = 2;

/// Version naming the older layout-only session record.
///
/// It is not the version accepted by ordinary device-section session admission, which
/// compares against [`WIRE_SESSION_SECTION_VERSION`]. No semantic facts are synthesized
/// from a legacy layout.
pub const LEGACY_SESSION_SECTION_VERSION: u32 = 1;

/// Device program plus backend requests, artifact packets, and optional execution facts.
///
/// The same carrier is embedded in text and binary images. Public construction does
/// not validate it: codec decoding applies shared device admission, including each
/// present sibling's independent version gate. Unknown struct keys fail Serde parsing.
/// This data is not a host allocation or a guarantee that any backend can execute it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDeviceSection {
    /// Canonical backend-neutral wire program and its independently checked version.
    pub device_program: FmirDeviceProgramSection,
    /// Optional static selection records; `None` carries no executor extension.
    /// Their absence does not cause runtime bindings or selections to be synthesized.
    #[serde(default)]
    pub executor_plan: Option<FmirExecutorPlanSection>,
    /// Backend request; `Auto` defers choice, while explicit requests are admitted by presence.
    pub selection: FmirDeviceSelection,
    /// Declared backend payloads and their packet metadata, outside canonical program bytes.
    /// Each artifact has its own content/packet identity; an empty list is allowed with `Auto`.
    pub artifacts: FmirDeviceArtifactsSection,
    /// Named host f32 vectors, excluded from canonical program bytes and artifact digests.
    /// Empty means no host values were carried, not zero-filled inputs. Shared admission does
    /// not verify these against the program.
    pub declared_inputs: Vec<FmirDeviceInput>,
    /// Optional distributed placement and delivered logical plan; `None` carries none.
    /// When present, its own version, validation, equivalence, and hash checks run during
    /// admission. Presence alone does not establish a supported distributed execution route.
    pub distributed: Option<FmirDistributedExecutionSection>,
    /// Optional layout-and-cadence session facts; `None` carries no session declaration.
    /// When present, the independent version and layout/schedule checks run at admission.
    /// This field is not the standalone [`FmirSessionSectionV2`] semantic carrier.
    pub session: Option<FmirSessionSection>,
}

/// Versioned backend-neutral program, separate from artifacts and host input values.
///
/// The `program` is the canonical program-byte substrate. Its nested version is
/// checked independently of outer image and artifact ABI versions; no lockstep
/// relationship is enforced by this carrier's constructors or deserializer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDeviceProgramSection {
    /// Nested device-program version; admission requires
    /// [`crate::schema::WIRE_DEVICE_PROGRAM_VERSION`] before semantic validation.
    pub v: u32,
    /// Typed kernels, launches, resources, lifetimes, results, and dependency/semantic facts.
    pub program: WireDeviceProgram,
    /// The KIR class records of the kernels whose launch KIR owns, ordered by
    /// entry. Per-target launch facts, so they ride beside the
    /// canonical program rather than inside it; empty when no kernel is KIR's.
    pub kir: Vec<WireKirKernel>,
}

/// The KIR class records of one kernel unit, for every target it was printed
/// for (launch ownership: the dispatcher launches these records and replays
/// no planner logic).
///
/// A record has no body: the printed class programs ride the section's
/// artifacts. Each target's list is an ordered class list, the shape
/// `radix_kir::check_classes` accepts (one target, the last class `Always`,
/// no other class `Always`); admission checks it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireKirKernel {
    /// The unit's entry; names a kernel of the program, once.
    pub entry: String,
    /// That kernel's MIR function.
    pub function: u32,
    /// One ordered class list per target, in target-name order.
    pub targets: Vec<WireKirClasses>,
}

/// One target's ordered class list of a kernel: tried in order, the first
/// class whose predicate holds is launched, and the last is `Always`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireKirClasses {
    #[cfg(feature = "kir")]
    pub classes: Vec<radix_kir::DispatchRecord>,
    // Preserve the text carrier without interpreting private KIR records. Admission
    // rejects every nonempty KIR record set when that validator is unavailable.
    #[cfg(not(feature = "kir"))]
    pub classes: Vec<serde_json::Value>,
}

/// Static executor selections carried in [`FmirDeviceSection::executor_plan`].
///
/// Ordinary section admission requires the current section version, one ordered
/// selection per device kernel, and minimum field-shape consistency. No runtime cursor
/// facts are inferred from these static records. Unknown struct keys fail parsing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirExecutorPlanSection {
    /// Section version, checked before static selection validation.
    /// Ordinary device admission requires [`EXECUTOR_PLAN_SECTION_VERSION`].
    pub v: u32,
    /// One static selection per kernel, in device-program order; indices must match positions.
    /// Empty is admitted only when the carried device program also has no kernels.
    pub plans: Vec<WireExecutorPlan>,
}

impl FmirExecutorPlanSection {
    /// Project MIR static selections in their existing order and stamp the current section version.
    ///
    /// No count/order/field validation is performed; the caller must keep the extension
    /// coherent with the matching device program and supply `u32`-representable kernel indices.
    /// The wire projection substitutes `u32::MAX` for an unrepresentable index. Empty selections
    /// remain empty. The result still uses static records, not runtime binding facts.
    #[must_use]
    #[cfg(feature = "kir")]
    pub fn from_executor_plan(plan: &radix_kir_lower::ExecutorPlanExtension) -> Self {
        Self {
            v: EXECUTOR_PLAN_SECTION_VERSION,
            plans: plan
                .selections
                .iter()
                .map(WireExecutorPlan::from_mir)
                .collect(),
        }
    }

    /// Test only whether `v` equals the ordinary device-admission version.
    ///
    /// `true` does not validate selection count, order, fields, or agreement with a program.
    /// A legacy version returns `false` even though separate legacy admission exists.
    #[must_use]
    pub const fn has_supported_version(&self) -> bool {
        self.v == EXECUTOR_PLAN_SECTION_VERSION
    }
}

/// Standalone runtime-binding executor carrier, distinct from static `plans`.
///
/// This is not the type of [`FmirDeviceSection::executor_plan`]. Its `runtime_bindings`
/// shape requires the separate executor-plan v2 admission helpers in `crate::schema`;
/// construction or a matching `v` alone is not admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirExecutorPlanSectionV2 {
    /// Section version only; a current value is necessary but not sufficient for v2 admission.
    /// A projected static-only payload is stamped with the legacy version instead.
    pub v: u32,
    /// Selections, allocation/view facts, and tagged launch-binding sources for v2 admission.
    /// These are not automatically substituted for the ordinary device field's static `plans`.
    pub runtime_bindings: WireExecutorPlanV2,
}

impl FmirExecutorPlanSectionV2 {
    /// Wrap the supplied runtime payload unchanged and stamp the current section version.
    ///
    /// Does not check the payload ABI version, runtime tags, geometry, or whether it contains
    /// runtime bindings at all. The caller must run the separate v2 admission checks.
    #[must_use]
    pub fn from_runtime_bindings(runtime_bindings: WireExecutorPlanV2) -> Self {
        Self {
            v: EXECUTOR_PLAN_SECTION_VERSION,
            runtime_bindings,
        }
    }

    /// Project MIR executor facts, choosing the section version from tagged launch sources.
    ///
    /// Any `runtime_source.is_runtime()` makes the section current-version; otherwise it
    /// uses [`LEGACY_EXECUTOR_PLAN_SECTION_VERSION`], including for no launch bindings.
    /// Selection and launch indices must fit `u32`; the wire projection substitutes `u32::MAX`
    /// for an unrepresentable index. It does not run v2 admission, so a current version is
    /// not proof that a source, allocation, or view is valid.
    #[must_use]
    #[cfg(feature = "kir")]
    pub fn from_executor_plan(
        plan: &radix_kir_lower::device_program_plans::ExecutorPlanExtensionV2,
    ) -> Self {
        let v = if plan
            .launch_bindings
            .iter()
            .any(|binding| binding.runtime_source.is_runtime())
        {
            EXECUTOR_PLAN_SECTION_VERSION
        } else {
            LEGACY_EXECUTOR_PLAN_SECTION_VERSION
        };
        Self {
            v,
            runtime_bindings: WireExecutorPlanV2::from_mir(plan),
        }
    }

    /// Test only the section's equality with [`EXECUTOR_PLAN_SECTION_VERSION`].
    ///
    /// Does not inspect payload ABI or runtime sources. `false` selects no compatibility
    /// conversion, and `true` is not a substitute for executor-plan v2 admission.
    #[must_use]
    pub const fn has_supported_version(&self) -> bool {
        self.v == EXECUTOR_PLAN_SECTION_VERSION
    }
}

/// One named host input vector, stored as run data rather than program semantics.
///
/// Shared section admission does not check name resolution, shape, uniqueness, or
/// value count here. The consuming execution route must match values to its input
/// buffers before upload; no buffer is allocated by constructing this record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDeviceInput {
    /// Input-buffer name to resolve in the matching program; this carrier does not check it.
    pub name: String,
    /// Flat row-major f32 input values. An empty vector supplies no elements, not a fill policy;
    /// the execution consumer must check the required element count and supported shape.
    pub values: Vec<f32>,
}

/// Per-artifact mapping from logical kernel entrypoint to emitted launch symbol.
///
/// It contributes to packet identity, not canonical program identity. Admission checks
/// unique logical `entry` strings but not symbol existence or program coverage.
/// Producers may leave the map empty when logical and emitted launch names coincide
/// (the Metal producer does so); resolution belongs to preparation/launch policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDeviceSymbol {
    /// Logical kernel-entry identity; admission requires uniqueness within its artifact.
    pub entry: String,
    /// Emitted entry symbol to launch; shared admission does not verify it against payload text.
    pub symbol: String,
}

/// Accepted nested reflection version, independent of artifact ABI and image versions.
///
/// Version 2 represents MIR function identity numerically rather than as text. Device
/// admission checks this value before digest verification: a valid hash cannot make
/// an unsupported reflection layout interpretable.
pub const ARTIFACT_REFLECTION_VERSION: u32 = 2;

/// Versioned kernel/resource reflection projected from MIR GPU reflection.
///
/// These structured identity fields contribute to packet hashing in canonical order.
/// The projection is not a complete layout snapshot: resource types, access, and
/// other MIR reflection facts are not carried here. Admission checks the version and
/// packet integrity, not full consistency with program or emitted shader contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirArtifactReflection {
    /// Nested version; a present carrier must equal [`ARTIFACT_REFLECTION_VERSION`].
    pub v: u32,
    /// Reflected kernel rows; empty declares no rows. Hashing sorts by function and entry name
    /// without mutating this vector; section admission does not require complete kernel coverage.
    pub kernels: Vec<FmirReflectedKernel>,
}

/// Kernel identity and resource rows included in an artifact's reflection digest.
///
/// Numeric function identity is preserved from MIR rather than recovered from text.
/// Hashing orders these rows by function ID and entry name; it does not validate
/// membership in the corresponding MIR program or deduplicate rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirReflectedKernel {
    /// Numeric `.0` of the matching program's `MirFunctionId`, not an arena index or global ID.
    /// This carrier does not verify membership or reconstruct identity from `entry_name`.
    pub function: u32,
    /// Emitted entry name retained for identity and diagnostics, separate from MIR function ID.
    pub entry_name: String,
    /// Declared resource identity pairs; empty declares none. Hashing sorts by binding and name
    /// without requiring unique bindings or full resource coverage.
    pub resources: Vec<FmirReflectedResource>,
}

impl FmirArtifactReflection {
    /// Project MIR kernel/resource identity fields and stamp the current reflection version.
    ///
    /// Preserves kernel/resource order, copies numeric function IDs and emitted names,
    /// and uses `binding:<index>` only when a resource has no source name. Other reflection
    /// facts are omitted. No sorting, consistency check, or digest installation occurs;
    /// the caller must keep IDs associated with the matching MIR program.
    #[must_use]
    pub fn from_mir_reflection(reflection: &radix_mir::abi::MirGpuReflection) -> Self {
        Self {
            v: ARTIFACT_REFLECTION_VERSION,
            kernels: reflection
                .kernels
                .iter()
                .map(FmirReflectedKernel::from_mir_kernel)
                .collect(),
        }
    }
}

impl FmirReflectedKernel {
    /// Copy the wire-visible identity subset without trying to infer names from shader text.
    /// The binding-index fallback keeps unnamed resources identifiable in packet metadata.
    fn from_mir_kernel(kernel: &radix_mir::abi::MirKernelReflection) -> Self {
        Self {
            function: kernel.function.0,
            entry_name: kernel.entry_name.clone(),
            resources: kernel
                .resources
                .iter()
                .map(|resource| FmirReflectedResource {
                    name: resource
                        .source_name
                        .clone()
                        .unwrap_or_else(|| format!("binding:{}", resource.binding)),
                    binding: resource.binding,
                })
                .collect(),
        }
    }
}

/// Resource name and binding index included in one kernel's reflection identity.
///
/// This is only the carried identity pair, not a resource layout or access contract.
/// Hashing orders rows by binding and name; uniqueness is not checked here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirReflectedResource {
    /// Source resource name when present, otherwise `binding:<index>` from MIR projection.
    /// An explicitly empty source name is preserved, not replaced by the fallback.
    pub name: String,
    /// Backend binding index copied from reflection; group/type/access facts are not stored here.
    pub binding: u32,
}

/// Backend request to resolve when preparing/running an admitted image.
///
/// Serde uses lowercase variant names. `Unknown` is an explicit string-carrying
/// variant, not an automatic fallback for arbitrary unknown Serde variant names.
/// Section admission allows `Auto`, requires artifact presence for explicit known
/// requests, and rejects an explicit unknown request without remapping it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FmirDeviceSelection {
    /// Defer backend choice; admission does not require any artifact for this request.
    Auto,
    /// Request Metal; admission requires an artifact with the `metal` backend spelling.
    Metal,
    /// Request CUDA; admission requires an artifact with the `cuda` backend spelling.
    Cuda,
    /// Request AMD GPU execution; admission requires an artifact with the `amd` spelling.
    Amd,
    /// Carry an explicit unrecognized selection ID; section admission rejects it as unknown.
    Unknown(String),
}

impl FmirDeviceSelection {
    /// Return an owned diagnostic/selection ID (`auto`, `metal`, `cuda`, or `amd`).
    ///
    /// For `Unknown`, returns the carried string unchanged, including an empty string.
    /// This does not serialize, normalize, validate, or resolve the request.
    #[must_use]
    pub fn spelling(&self) -> String {
        match self {
            Self::Auto => "auto".to_owned(),
            Self::Metal => "metal".to_owned(),
            Self::Cuda => "cuda".to_owned(),
            Self::Amd => "amd".to_owned(),
            Self::Unknown(id) => id.clone(),
        }
    }
}

/// Declared artifact packets, each with independent content and metadata identity.
///
/// An empty/default section declares no artifacts; `Auto` selection permits this at
/// admission, while a known explicit selection requires a matching packet. Neither
/// packet order nor multiplicity chooses the artifact that execution will use.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDeviceArtifactsSection {
    /// Packets in producer order. Empty is valid as an artifact list; explicit backend selection
    /// may still reject it. Admission does not require one packet per backend or unique packets.
    pub artifact: Vec<FmirDeviceArtifact>,
}

/// Device compiler input or finalized payload bound to declared metadata by digests.
///
/// A producer must supply a coherent encoding, supported ABI/reflection versions,
/// admitted known-backend metadata, unique features/entrypoints, correct content and
/// packet digests, and stage-appropriate parent provenance before section admission.
/// Helpers compute values but do not establish these obligations automatically.
/// Unknown-backend packets retain general integrity checks and are preserved rather
/// than remapped; an explicit unknown selection still fails admission.
///
/// This identifies an artifact, not backend-neutral program semantics. Integrity is
/// not producer authentication, host compatibility, or proof that emitted code agrees
/// with the MIR program. Public fields and Serde construction do not create a proof token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDeviceArtifact {
    /// Backend identity; explicit `Unknown` packets are retained with general integrity checks,
    /// not silently remapped to a known variant. This does not establish host availability.
    pub backend: FmirDeviceBackend,
    /// Declared payload format checked against known-backend compatibility rows.
    pub format: DeviceArtifactFormat,
    /// Materialization posture that controls the parent-provenance requirement.
    pub stage: MaterializationStage,
    /// Target ID and duplicate-free required features, checked with the applicable table.
    pub target: DeviceTargetId,
    /// Artifact ABI version; must match [`crate::schema::ARTIFACT_ABI_VERSION`] at admission.
    pub abi_version: u32,
    /// Decoded payload bytes, including an allowed empty payload; content identity hashes exactly
    /// these bytes, never their transport spelling. Admission does not validate shader syntax.
    pub bytes: Vec<u8>,
    /// Text/binary declaration to cross-check against `bytes`. Length, tag, and base64 fields
    /// are transport facts and do not contribute to the packet digest.
    pub encoding: DevicePayloadEncoding,
    /// Logical-entry to emitted-symbol map, sorted internally for packet hashing.
    /// Empty declares no mapping (as used by Metal); repeated logical entries fail admission,
    /// but symbol existence and program coverage are not checked here.
    pub entrypoints: Vec<FmirDeviceSymbol>,
    /// Stored `sha256:<64 lowercase hex>` digest of `bytes`. Producers must assign it before
    /// computing packet identity; admission recomputes it and requires exact equality.
    pub content_sha256: String,
    /// Stored digest of canonical metadata plus the stored content digest and any parent.
    /// Admission compares it with [`FmirDeviceArtifact::compute_packet_sha256`]; it is not
    /// a signature or the backend-neutral program identity.
    pub packet_sha256: String,
    /// Hash-bound parent: `None` is required for compiler input; finalized artifacts require
    /// `Some` matching the packet digest of a compiler-input sibling with the same backend
    /// spelling and target ID. Differing sibling identities are ambiguous and rejected.
    pub compiler_input_packet_sha256: Option<String>,
    /// Optional versioned kernel/resource identity rows included in canonical packet hashing.
    /// `None` folds no reflection fields. `serde(default)` permits a missing field where
    /// the deserializer supports omission. Compatibility with arbitrary older postcard layouts
    /// is not verified; the attribute alone does not establish it. `Some` has its own version gate.
    #[serde(default)]
    pub reflection: Option<FmirArtifactReflection>,
}

impl FmirDeviceArtifact {
    /// Build `binary:<tag>:<actual-byte-length>:<actual-unpadded-base64>` from payload bytes.
    ///
    /// Returns an empty string for text encoding. For binary encoding, uses the stored
    /// tag but recomputes length/base64 from `bytes`, ignoring the declared redundant
    /// values; this helper therefore does not validate the declaration or repair it.
    #[must_use]
    pub fn binary_payload_spelling(&self) -> String {
        match &self.encoding {
            DevicePayloadEncoding::Text => String::new(),
            DevicePayloadEncoding::Binary { encoding_tag, .. } => format!(
                "binary:{encoding_tag}:{}:{}",
                self.bytes.len(),
                canonical_unpadded_base64(&self.bytes)
            ),
        }
    }

    /// Return canonical `sha256:<64 lowercase hex>` over exactly `bytes`.
    ///
    /// Empty bytes hash normally. Encoding metadata is excluded; this method neither
    /// validates the payload nor assigns `content_sha256` or updates packet identity.
    #[must_use]
    pub fn compute_content_sha256(&self) -> String {
        crate::schema::sha256_digest(&self.bytes)
    }

    /// Return canonical metadata identity using the currently stored content digest.
    ///
    /// Hashes ABI, backend/format/stage, target, sorted features and entrypoints, sorted
    /// reflection when present, stored `content_sha256`, and optional parent digest.
    /// Equivalent vector orderings hash identically; sorting does not remove duplicates.
    /// Encoding metadata and raw payload bytes are not direct inputs.
    ///
    /// This does not recompute content identity or modify `packet_sha256`. Producers must
    /// first assign the correct content digest; admission checks both digests separately.
    /// Unsupported versions or invalid metadata can still be hashed by this method.
    #[must_use]
    pub fn compute_packet_sha256(&self) -> String {
        crate::schema::packet_sha256_canonical(
            self.abi_version,
            &self.backend.spelling(),
            &self.format.spelling(),
            self.stage,
            &self.target.id,
            &self.target.required_features,
            &self.entrypoints,
            self.reflection.as_ref(),
            &self.content_sha256,
            self.compiler_input_packet_sha256.as_deref(),
        )
    }

    /// Sort hash-relevant vectors in place without changing identities or payload bytes.
    ///
    /// Orders features lexically, entrypoints by logical entry then symbol, reflection
    /// kernels by function then entry name, and resources by binding then name. Does not
    /// deduplicate, validate, or recompute stored digests. Hashing already sorts internally,
    /// so this gives a canonical stored order rather than a prerequisite for hashing.
    pub fn canonicalize_artifact(&mut self) {
        self.target.required_features.sort();
        self.entrypoints.sort_by(|left, right| {
            (left.entry.as_str(), left.symbol.as_str())
                .cmp(&(right.entry.as_str(), right.symbol.as_str()))
        });
        if let Some(reflection) = &mut self.reflection {
            reflection.kernels.sort_by(|left, right| {
                (left.function, left.entry_name.as_str())
                    .cmp(&(right.function, right.entry_name.as_str()))
            });
            for kernel in &mut reflection.kernels {
                kernel.resources.sort_by(|left, right| {
                    (left.binding, left.name.as_str()).cmp(&(right.binding, right.name.as_str()))
                });
            }
        }
    }

    /// Cross-check the explicit encoding against raw payload bytes without changing either.
    ///
    /// Text checks only UTF-8 validity and absence of a leading BOM, not syntax or textual
    /// normalization. Binary requires a nonempty tag, exact byte length, and the standard
    /// unpadded base64 of `bytes`; it does not restrict tag vocabulary or decode a string.
    /// Empty bytes are allowed if the matching declaration is valid.
    ///
    /// # Errors
    ///
    /// Returns the first [`DevicePayloadEncodingError`]: invalid UTF-8 or BOM for text;
    /// empty tag, mismatched length, or noncanonical base64 for binary. It does not check
    /// artifact digests, declared format, stage, or versions.
    pub fn validate_encoding(&self) -> Result<(), DevicePayloadEncodingError> {
        match &self.encoding {
            DevicePayloadEncoding::Text => {
                let text = std::str::from_utf8(&self.bytes).map_err(|error| {
                    DevicePayloadEncodingError::Utf8CanonicalityMismatch {
                        detail: error.to_string(),
                    }
                })?;
                if text.starts_with('\u{feff}') {
                    return Err(DevicePayloadEncodingError::Utf8Bom {
                        detail: "text payload begins with a UTF-8 BOM".to_owned(),
                    });
                }
                Ok(())
            }
            DevicePayloadEncoding::Binary {
                encoding_tag,
                decoded_byte_length,
                canonical_unpadded_base64: declared_base64,
            } => validate_binary_encoding(
                &self.bytes,
                encoding_tag,
                *decoded_byte_length,
                declared_base64,
            ),
        }
    }
}

/// Check redundant binary transport facts against bytes, in diagnostic-priority order.
///
/// A nonempty tag is required before length and canonical base64 checks. Comparing
/// against a fresh encoding rejects padding, alternate alphabets, or content mismatch
/// without accepting an independently decoded but noncanonical spelling. Empty bytes
/// are valid with zero length, empty base64, and a nonempty tag.
fn validate_binary_encoding(
    bytes: &[u8],
    encoding_tag: &str,
    decoded_byte_length: u64,
    declared_base64: &str,
) -> Result<(), DevicePayloadEncodingError> {
    if encoding_tag.is_empty() {
        return Err(DevicePayloadEncodingError::EncodingTagEmpty);
    }
    if decoded_byte_length != bytes.len() as u64 {
        return Err(DevicePayloadEncodingError::DecodedByteLengthMismatch {
            declared: decoded_byte_length,
            actual: bytes.len(),
        });
    }
    let canonical = canonical_unpadded_base64(bytes);
    if canonical != declared_base64 {
        return Err(DevicePayloadEncodingError::Base64CanonicalityMismatch {
            detail: format!(
                "declared `{declared_base64}` is not the canonical unpadded base64 (`{canonical}`) of the decoded bytes"
            ),
        });
    }
    Ok(())
}

/// Backend identity attached to an artifact; `auto` is a request, not a backend.
///
/// Known variants receive compatibility-table checks, which do not prove the leaf is
/// compiled into a consumer or hardware is installed. `Unknown` explicitly carries an
/// unfamiliar ID and preserves its spelling; it is not Serde's catch-all for arbitrary
/// variant names. Unknown packets skip leaf policy but retain general integrity checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FmirDeviceBackend {
    /// Apple Metal backend; payload format/stage still needs table admission.
    Metal,
    /// NVIDIA CUDA backend; neither this variant nor PTX presence proves host support.
    Cuda,
    /// AMD GPU backend with the `amd` spelling; compatibility rows define admitted targets.
    Amd,
    /// Carry a backend ID outside the known variants, preserving the supplied string.
    /// General integrity checks still apply, but leaf-specific target/combination checks
    /// are skipped; this is not permission to execute an unknown backend.
    Unknown(String),
}

impl FmirDeviceBackend {
    /// Return an owned backend ID (`metal`, `cuda`, or `amd`) for metadata and diagnostics.
    ///
    /// `Unknown` returns its carried string unchanged, even if empty or equal to a known
    /// spelling. This method does not change the enum variant or perform admission.
    #[must_use]
    pub fn spelling(&self) -> String {
        match self {
            Self::Metal => "metal".to_owned(),
            Self::Cuda => "cuda".to_owned(),
            Self::Amd => "amd".to_owned(),
            Self::Unknown(id) => id.clone(),
        }
    }
}

/// Declared payload format, never inferred from bytes or encoding tag.
///
/// Known-backend admission permits only the format/stage combinations in its table.
/// An unfamiliar format can be carried explicitly as `Unknown`; acceptance depends on
/// the backend policy (unknown-backend packets skip that table check).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DeviceArtifactFormat {
    /// Metal Shading Language source format ID.
    Msl,
    /// NVIDIA PTX format ID.
    Ptx,
    /// WGSL source format ID; representation alone does not imply an admitted backend route.
    Wgsl,
    /// LLVM IR format ID.
    LlvmIr,
    /// ELF object format ID; a declaration is not ELF validation.
    Elf,
    /// Carry an unfamiliar format spelling explicitly, without normalizing or inferring it.
    Unknown(String),
}

impl DeviceArtifactFormat {
    /// Return the declared format ID for packet hashing and compatibility comparisons.
    ///
    /// Known IDs are lowercase/kebab-case; `Unknown` preserves its string, even if empty
    /// or equal to a known spelling. This is not format inference or validation.
    #[must_use]
    pub fn spelling(&self) -> String {
        match self {
            Self::Msl => "msl".to_owned(),
            Self::Ptx => "ptx".to_owned(),
            Self::Wgsl => "wgsl".to_owned(),
            Self::LlvmIr => "llvm-ir".to_owned(),
            Self::Elf => "elf".to_owned(),
            Self::Unknown(id) => id.clone(),
        }
    }
}

/// Whether payload bytes are compiler input or a finalized host-loadable artifact.
///
/// Admission requires compiler inputs to have no parent provenance and finalized
/// artifacts to name a matching compiler-input sibling. The enum alone neither runs a
/// materializer nor establishes that a payload is a valid binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MaterializationStage {
    /// Input to a backend materializer; parent provenance must be absent at admission.
    CompilerInput,
    /// Materialized payload; admission requires hash-bound compiler-input sibling provenance.
    FinalizedBinary,
}

impl MaterializationStage {
    /// Return the fixed `compiler-input` or `finalized-binary` packet-identity spelling.
    /// This does not inspect payload bytes or enforce the parent-provenance rule.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::CompilerInput => "compiler-input",
            Self::FinalizedBinary => "finalized-binary",
        }
    }
}

/// Declared target spelling and set-like required feature strings for an artifact.
///
/// Known backend variants are checked against a compatibility table; unknown backend
/// variants still require duplicate-free features but skip leaf-specific allowlists.
/// The carrier is not a hardware query and does not normalize strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceTargetId {
    /// Exact target ID (for example `macos-arm64` or `sm_120`), not a discovered host target.
    pub id: String,
    /// Set-like feature strings; empty adds no feature requirements. Hashing sorts them,
    /// but admission rejects duplicates rather than silently deduplicating.
    pub required_features: Vec<String>,
}

/// Explicit interpretation of the artifact's raw byte vector.
///
/// Text requires UTF-8 without a leading BOM. Binary retains both the raw bytes and a
/// redundant length/base64 declaration that `FmirDeviceArtifact::validate_encoding`
/// cross-checks. The encoding tag is transport metadata, not format inference;
/// encoding fields are not inputs to the packet digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DevicePayloadEncoding {
    /// Raw bytes must be UTF-8 without a leading BOM; no language syntax check is implied.
    Text,
    /// Raw bytes accompanied by redundant transport facts, validated against those same bytes.
    Binary {
        /// Nonempty transport label; encoding validation does not restrict its vocabulary.
        encoding_tag: String,
        /// Declared raw-byte count; validation requires equality with the payload vector length.
        decoded_byte_length: u64,
        /// Standard-alphabet base64 without `=` padding; must encode exactly the raw payload bytes.
        /// Empty is correct only for empty payload bytes.
        canonical_unpadded_base64: String,
    },
}

/// A failed cross-check between payload bytes and an explicit encoding declaration.
///
/// `Display` gives explanatory text; callers should match variants for structured
/// facts. Section admission wraps these in
/// [`crate::error::FmirImageError::ArtifactEncodingMismatch`] with the backend spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DevicePayloadEncodingError {
    /// The raw text bytes are invalid UTF-8.
    /// `detail` is the UTF-8 decoder's explanation, not a stable machine-readable code.
    Utf8CanonicalityMismatch { detail: String },
    /// The text payload begins with a UTF-8 BOM.
    /// `detail` explains the rejected prefix; valid UTF-8 alone does not permit it.
    Utf8Bom { detail: String },
    /// A binary declaration has an empty tag; tag vocabulary is otherwise unrestricted.
    EncodingTagEmpty,
    /// The declared decoded length differs from the raw vector length.
    /// `declared` is the carried byte count; `actual` is the byte count of `bytes`.
    DecodedByteLengthMismatch { declared: u64, actual: usize },
    /// Declared base64 differs from the canonical unpadded encoding of raw bytes.
    /// `detail` contains declared/computed spelling context; no partial decode is returned.
    Base64CanonicalityMismatch { detail: String },
}

impl std::fmt::Display for DevicePayloadEncodingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Utf8CanonicalityMismatch { detail } => {
                write!(f, "text payload is not canonical UTF-8: {detail}")
            }
            Self::Utf8Bom { detail } | Self::Base64CanonicalityMismatch { detail } => {
                write!(f, "{detail}")
            }
            Self::EncodingTagEmpty => {
                write!(f, "binary payload carries an empty encoding tag")
            }
            Self::DecodedByteLengthMismatch { declared, actual } => write!(
                f,
                "binary payload declares {declared} decoded bytes but the artifact carries {actual}"
            ),
        }
    }
}

/// Encode bytes with the standard base64 alphabet and no `=` padding.
///
/// Returns an owned ASCII string; empty input returns an empty string. The result is
/// the spelling used for binary payload declarations, not the content-hash substrate.
/// The implementation processes bounded three-byte groups without an external codec
/// and performs no I/O.
#[must_use]
pub fn canonical_unpadded_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    // Zero-extension supplies the final partial sextets; emitting only the
    // characters justified by the chunk length keeps the spelling unpadded.
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(triple >> 18) as usize & 0x3f] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 0x3f] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[(triple >> 6) as usize & 0x3f] as char);
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[triple as usize & 0x3f] as char);
        }
    }
    out
}

/// Current session-section version checked independently of other FMIR versions.
///
/// The semantic carrier [`FmirSessionSectionV2`] stamps this value. Ordinary device
/// admission also compares the layout-only [`FmirSessionSection::v`] with it; that
/// gate does not replace the layout with the standalone semantic record.
pub const WIRE_SESSION_SECTION_VERSION: u32 = 2;

/// Layout-and-cadence session carrier embedded in [`FmirDeviceSection::session`].
///
/// Ordinary admission checks this shape's version, nonzero f32 KV layout, mode/slot
/// uniqueness and resolution, and lifetime/observation cadence consistency with the
/// device program. It does not upgrade `kv_layout` to the separate v2 semantic record.
/// No session is allocated or scheduled by constructing this data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirSessionSection {
    /// Independent section version, compared to [`WIRE_SESSION_SECTION_VERSION`] by ordinary
    /// admission even though this field shape carries only a KV layout.
    pub v: u32,
    /// Session-input slots and update cadences; empty declares no input cadence rows.
    /// Declared slots must be unique and resolve in the carried device program.
    pub inputs: Vec<WireSessionInput>,
    /// Workload modes (`prefill`/`scalar_decode`); admission requires at least one and no repeats.
    /// This is a declaration, not an ordered sequence of invocations.
    pub invocation_modes: Vec<WireInvocationMode>,
    /// Readback cadence; scalar decode requires per-invocation observation at admission.
    pub observation_cadence: WireSessionObservationCadence,
    /// Layout-only KV cache facts; admitted dimensions must be nonzero and dtype f32.
    /// Not a source of default values for [`FmirSessionSectionV2::semantic`].
    pub kv_layout: WireKvCacheLayout,
}

/// Standalone session carrier with a complete static KV-cache semantic record.
///
/// Its shape is distinct from the layout-only [`FmirSessionSection`] used by the
/// ordinary device field. Missing semantics are not filled from a smaller layout.
/// This carrier and its constructor perform no semantic admission or session setup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirSessionSectionV2 {
    /// Independent session version; the constructor stamps [`WIRE_SESSION_SECTION_VERSION`].
    pub v: u32,
    /// Delivered session-input cadence rows; the constructor preserves even empty/repeated rows.
    pub inputs: Vec<WireSessionInput>,
    /// Delivered workload modes, preserved without nonempty/uniqueness checks.
    pub invocation_modes: Vec<WireInvocationMode>,
    /// Delivered observation cadence; construction performs no schedule check.
    pub observation_cadence: WireSessionObservationCadence,
    /// Static KV-cache semantic record, carried as supplied without inference or validation.
    pub semantic: WireKvCacheSemanticV2,
}

impl FmirSessionSectionV2 {
    /// Wrap all supplied session facts unchanged and stamp the current session version.
    ///
    /// Does not fill missing facts, validate the semantic record, or compare cadence with
    /// a device program. Empty input/mode vectors are preserved; callers must separately
    /// establish any admission requirements before use.
    #[must_use]
    pub fn from_semantic(
        inputs: Vec<WireSessionInput>,
        invocation_modes: Vec<WireInvocationMode>,
        observation_cadence: WireSessionObservationCadence,
        semantic: WireKvCacheSemanticV2,
    ) -> Self {
        Self {
            v: WIRE_SESSION_SECTION_VERSION,
            inputs,
            invocation_modes,
            observation_cadence,
            semantic,
        }
    }

    /// Test only equality with [`WIRE_SESSION_SECTION_VERSION`].
    ///
    /// `true` does not validate static semantics or schedule facts; `false` does not invoke
    /// a legacy-layout conversion.
    #[must_use]
    pub const fn has_supported_version(&self) -> bool {
        self.v == WIRE_SESSION_SECTION_VERSION
    }
}
