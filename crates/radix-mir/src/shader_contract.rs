//! Canonical shader-contract facts and their projection into host-facing MIR reflection.
//!
//! `radix-module/src/driver/shader_contract.rs` resolves annotated source calls and supplies
//! vertex attributes, varyings, outputs, resource bindings, and pipeline state. This module
//! owns the neutral records and numeric-code decoders, not source-name resolution, shader
//! emission, device feature admission, or execution. Stage meaning comes from explicit roles,
//! never a member's spelling. Type IDs and source definitions belong to the accompanying
//! analysis; no arena or interner is reconstructed from these records.
//!
//! Public record construction is unchecked. Projection preserves caller order, copies/clones
//! fields into owned reflection, and drops fact-level provenance. Entry builders reject duplicate
//! interface locations; pipeline assembly delegates stage/varying checks to `abi` reflection.
//! Neither step validates all resource, layout, depth, or target-capability constraints.
//! Source-only entry provenance is authoritative: its legacy MIR function field is a zero
//! placeholder.
//!
//! Numeric decoders fail closed with `MirAbiError`, a table-specific issue, and the rejected
//! decimal code in `detail`; unknown depth comparisons never become a default test. Builders
//! return errors rather than emitting diagnostics, and inputs are not mutated. There are no
//! files, processes, or GPU side effects. `MirKernelReflection` and
//! `MirGraphicsPipelineReflection` carry the result onward to launch and render-pipeline consumers.

use crate::{
    MirAbiError, MirBoundResourceReflection, MirColorTargetFormat, MirDepthCompareFunction,
    MirDepthStencilState, MirFragmentOutputReflection, MirFunctionId,
    MirGraphicsPipelineReflection, MirInputStepMode, MirKernelProvenance, MirKernelReflection,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceReflection,
    MirKernelResourceRole, MirPrimitiveTopology, MirScalarLayout, MirType, MirVaryingInterpolation,
    MirVaryingReflection, MirVertexInputFormat, MirVertexInputReflection,
};
use radix_hir::DefId;
use radix_lexer::Span;
use serde::{Deserialize, Serialize};

// Stable message heads for the unsupported-code errors. Each decoder pairs
// its head with a per-table issue code and carries the offending numeric code
// as the detail, so a diagnostic identifies the table as well as the value.
const ERR_SHADER_VERTEX_FORMAT_CODE: &str = "unsupported shader vertex format code";
const ERR_SHADER_COLOR_TARGET_CODE: &str = "unsupported shader color target format code";
const ERR_SHADER_TOPOLOGY_CODE: &str = "unsupported shader primitive topology code";
const ERR_SHADER_DEPTH_COMPARE_CODE: &str = "unsupported shader depth compare code";
const ERR_SHADER_STEP_MODE_CODE: &str = "unsupported shader input step mode code";
const ERR_SHADER_INTERPOLATION_CODE: &str = "unsupported shader varying interpolation code";
const ERR_SHADER_RESOURCE_KIND_CODE: &str = "unsupported shader resource kind code";
const ERR_SHADER_RESOURCE_ROLE_CODE: &str = "unsupported shader resource role code";
const ERR_SHADER_RESOURCE_ACCESS_CODE: &str = "unsupported shader resource access code";
const ERR_SHADER_STAGE_IO_ROLE_CODE: &str = "unsupported shader stage-I/O role code";

/// Keep table identity separate from the rejected decimal code for downstream diagnostics.
fn unsupported_code_error(message: &'static str, issue: &'static str, code: u32) -> MirAbiError {
    MirAbiError::with_detail(message, issue, code.to_string())
}

/// Explicit stage-I/O role on contract records and on the reflection records
/// the builders produce.
///
/// Stage semantics come from this role, not from source-name spelling.
/// [`Self::Position`] is the vertex-position attribute, [`Self::Color`] is
/// color-valued stage I/O, and [`Self::Transform`] is the transform storage
/// resource. [`Self::Other`] is the default for attributes with no special
/// stage semantics (normals, texture coordinates, …).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ShaderStageIoRole {
    /// Vertex position attribute.
    Position,
    /// Color-valued stage input/output.
    Color,
    /// Transform resource (model/world/view-projection state).
    Transform,
    /// No special stage semantics; the neutral default.
    #[default]
    Other,
}

/// Decode a stage-I/O role: position `1`, color `2`, transform `3`, neutral `Other` `4`.
/// Zero is not a default role.
///
/// # Errors
/// Returns a table-specific error with the rejected code as decimal `detail` for values outside
/// `1..=4`.
pub fn stage_io_role_from_code(code: u32) -> Result<ShaderStageIoRole, MirAbiError> {
    match code {
        1 => Ok(ShaderStageIoRole::Position),
        2 => Ok(ShaderStageIoRole::Color),
        3 => Ok(ShaderStageIoRole::Transform),
        4 => Ok(ShaderStageIoRole::Other),
        _ => Err(unsupported_code_error(
            ERR_SHADER_STAGE_IO_ROLE_CODE,
            "shader_stage_io_role_code",
            code,
        )),
    }
}

/// Source identity and byte span retained by ingestion for diagnostics about a contract fact.
///
/// Reflection projection does not carry this record forward. The default has no definition and
/// a default span; it does not prove that a source location was recovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ContractProvenance {
    /// Definition in the originating analysis, or `None` when no identity is known.
    /// This can identify a contract API declaration rather than the shader entry itself.
    pub source: Option<DefId>,
    /// Source byte range for diagnostics; the default span is used when no range is supplied.
    /// A span alone carries no source-file identity.
    pub span: Span,
}

/// One vertex-buffer attribute supplying a shader input location.
///
/// Callers supply consistent format/offset/stride facts and unique stage input locations.
/// Record construction and projection do not check buffer bounds, alignment, or device limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderVertexAttribute {
    /// Owned source member name, or `None` for an unnamed attribute; not a resolved identity
    /// or an instruction to infer the stage-I/O role.
    pub semantic: Option<String>,
    /// Zero-based shader input location, not a vertex-buffer binding number.
    pub location: u32,
    /// Canonical vertex input format.
    pub format: MirVertexInputFormat,
    /// Byte offset of the attribute within its vertex buffer.
    pub offset_bytes: u64,
    /// Byte stride of the vertex buffer.
    pub stride_bytes: u64,
    /// Per-vertex or per-instance step mode.
    pub step_mode: MirInputStepMode,
    /// Explicit stage-I/O role.
    pub role: ShaderStageIoRole,
    /// Provenance + source span for diagnostics.
    pub provenance: ContractProvenance,
}

/// Value written by a vertex stage and consumed by a fragment stage.
///
/// The pipeline's reflection check requires matching varying locations, formats, and interpolation.
/// Callers must supply unique locations in both stages and populate the vertex entry's output
/// varyings separately; the vertex builder starts with none. Names and roles are not compared,
/// and constructing this record performs no cross-stage check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderVarying {
    /// Owned source label copied to reflection, not a `DefId` or a cross-stage identity key.
    /// An empty name is not rejected here.
    pub semantic: String,
    /// Zero-based inter-stage location; distinct from vertex-input and fragment-output slots.
    pub location: u32,
    /// Canonical varying format.
    pub format: MirVertexInputFormat,
    /// Interpolation mode (perspective, linear, flat).
    pub interpolation: MirVaryingInterpolation,
    /// Explicit stage-I/O role.
    pub role: ShaderStageIoRole,
    /// Provenance + source span for diagnostics.
    pub provenance: ContractProvenance,
}

/// One fragment-stage output location and its shader value format.
/// The attachment's color format is a separate pipeline-state fact; this record does not check
/// value/attachment compatibility or the device's attachment-count limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderFragmentOutput {
    /// Owned source label, or `None` if unknown. Current fragment-output reflection omits
    /// this label regardless of whether it is present.
    pub semantic: Option<String>,
    /// Zero-based fragment output location, independent of the stage's varying locations.
    pub location: u32,
    /// Canonical output format.
    pub format: MirVertexInputFormat,
    /// Explicit stage-I/O role.
    pub role: ShaderStageIoRole,
    /// Provenance + source span for diagnostics.
    pub provenance: ContractProvenance,
}

/// Resource slot and already-resolved cell layout supplied by shader-contract ingestion.
///
/// Slot uniqueness, semantic/layout agreement, count validity, and role/access consistency are
/// caller obligations. Projection does not query the type arena or reject contradictory fields;
/// it derives a saturating byte length from the supplied count and width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderResourceBinding {
    /// Declared bind-group number, not a dense reflection-vector index.
    pub group: u32,
    /// Declared binding number within `group`; callers must avoid conflicting slots.
    pub binding: u32,
    /// Payload kind, independently supplied from role and access. The numeric contract
    /// decoder accepts storage-buffer and runtime-extent kinds only.
    pub kind: MirKernelResourceKind,
    /// Canonical resource role (input/output).
    pub role: MirKernelResourceRole,
    /// Canonical resource access (read/write/read-write).
    pub access: MirKernelResourceAccess,
    /// Semantic cell type in the accompanying MIR validation arena; not reconstructed or
    /// compared with the supplied physical layout during projection.
    pub element_ty: MirType,
    /// Supplied scalar carrier layout, unchecked against `element_ty` and byte width.
    pub element_layout: MirScalarLayout,
    /// Bytes per whole cell; zero is not rejected by this data model or its projection.
    pub element_byte_width: u16,
    /// Cell count used verbatim for reflection, including zero. Projection simply multiplies
    /// by byte width; it does not interpret runtime-shape sentinels or recover tensor extents.
    pub element_count: u64,
    /// Owned source name, or `None` when unavailable; neither case changes slot identity.
    pub source_name: Option<String>,
    /// Explicit stage-I/O role (declared on the contract call).
    pub stage_io_role: ShaderStageIoRole,
    /// Provenance + source span for diagnostics.
    pub provenance: ContractProvenance,
}

/// Bound-resource contract: a stage parameter of an opaque library type that
/// occupies a `(group, binding)` slot. The bound type's name is supplied by the
/// caller when the fact is projected onto reflection; the compiler attaches no
/// meaning to it. This fact has no cell layout or access fields and does not enter the ordinary
/// buffer-resource list automatically; callers attach the projected bound resource separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderBoundResourceBinding {
    /// Declared bind-group number, not a dense reflection-vector index.
    pub group: u32,
    /// Declared binding number within `group`; callers must avoid conflicting slots.
    pub binding: u32,
    /// Source name of the bound stage parameter.
    pub source_name: String,
    /// Provenance + source span for diagnostics.
    pub provenance: ContractProvenance,
}

/// Pipeline-state contract: draw-prerequisite configuration for a graphics
/// pipeline (topology, color targets, depth/stencil, vertex count).
/// The pipeline builder requires nonempty color targets but otherwise copies this state; the
/// record does not prove render-target compatibility or device support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderPipelineState {
    /// Primitive topology for draw calls.
    pub topology: MirPrimitiveTopology,
    /// Attachment formats in target order. An empty list can be represented but pipeline
    /// assembly refuses it, including for a depth-only draw.
    pub color_target_formats: Vec<MirColorTargetFormat>,
    /// Requested depth/stencil configuration, or `None` for no configured depth/stencil state.
    /// Copied without checking attachment presence or validating its masks and compare function.
    pub depth_stencil: Option<MirDepthStencilState>,
    /// Number of vertices requested by the draw, not a byte size; zero is preserved here.
    pub vertex_count: u32,
    /// Provenance + source span for diagnostics.
    pub provenance: ContractProvenance,
}

/// Decode shader input formats: `2` = float32x2, `3` = float32x3, `4` = float32x4.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback vertex format is selected.
pub fn vertex_format_from_code(code: u32) -> Result<MirVertexInputFormat, MirAbiError> {
    match code {
        2 => Ok(MirVertexInputFormat::Float32x2),
        3 => Ok(MirVertexInputFormat::Float32x3),
        4 => Ok(MirVertexInputFormat::Float32x4),
        _ => Err(unsupported_code_error(
            ERR_SHADER_VERTEX_FORMAT_CODE,
            "mir_shader_format_code_unsupported",
            code,
        )),
    }
}

/// Decode attachment formats: `1` = BGRA8 unorm, `2` = BGRA8 unorm sRGB.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback color target is selected.
pub fn color_target_format_from_code(code: u32) -> Result<MirColorTargetFormat, MirAbiError> {
    match code {
        1 => Ok(MirColorTargetFormat::Bgra8Unorm),
        2 => Ok(MirColorTargetFormat::Bgra8UnormSrgb),
        _ => Err(unsupported_code_error(
            ERR_SHADER_COLOR_TARGET_CODE,
            "mir_shader_color_target_code_unsupported",
            code,
        )),
    }
}

/// Decode topology: `1` = triangle list, `2` = line list, `3` = point list.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback topology is selected.
pub fn primitive_topology_from_code(code: u32) -> Result<MirPrimitiveTopology, MirAbiError> {
    match code {
        1 => Ok(MirPrimitiveTopology::TriangleList),
        2 => Ok(MirPrimitiveTopology::LineList),
        3 => Ok(MirPrimitiveTopology::PointList),
        _ => Err(unsupported_code_error(
            ERR_SHADER_TOPOLOGY_CODE,
            "mir_shader_topology_code_unsupported",
            code,
        )),
    }
}

/// Decode depth comparison: less `1`, equal `2`, less/equal `3`, greater `4`, not-equal `5`,
/// greater/equal `6`, always `7`. There is no numeric code for `Never` in this table.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback depth compare is selected.
///
/// Fail-closed by design: an unknown depth-compare code must error rather
/// than degrade to a default function such as `Never`, which would silently
/// change which fragments pass the depth test.
pub fn depth_compare_function_from_code(code: u32) -> Result<MirDepthCompareFunction, MirAbiError> {
    match code {
        1 => Ok(MirDepthCompareFunction::Less),
        2 => Ok(MirDepthCompareFunction::Equal),
        3 => Ok(MirDepthCompareFunction::LessEqual),
        4 => Ok(MirDepthCompareFunction::Greater),
        5 => Ok(MirDepthCompareFunction::NotEqual),
        6 => Ok(MirDepthCompareFunction::GreaterEqual),
        7 => Ok(MirDepthCompareFunction::Always),
        _ => Err(unsupported_code_error(
            ERR_SHADER_DEPTH_COMPARE_CODE,
            "mir_shader_depth_compare_code_unsupported",
            code,
        )),
    }
}

/// Decode input stepping: `1` advances per vertex, `2` advances per instance.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback input step mode is selected.
pub fn input_step_mode_from_code(code: u32) -> Result<MirInputStepMode, MirAbiError> {
    match code {
        1 => Ok(MirInputStepMode::Vertex),
        2 => Ok(MirInputStepMode::Instance),
        _ => Err(unsupported_code_error(
            ERR_SHADER_STEP_MODE_CODE,
            "mir_shader_step_mode_code_unsupported",
            code,
        )),
    }
}

/// Decode varying interpolation: perspective `1`, linear `2`, flat `3`.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback interpolation is selected.
pub fn varying_interpolation_from_code(code: u32) -> Result<MirVaryingInterpolation, MirAbiError> {
    match code {
        1 => Ok(MirVaryingInterpolation::Perspective),
        2 => Ok(MirVaryingInterpolation::Linear),
        3 => Ok(MirVaryingInterpolation::Flat),
        _ => Err(unsupported_code_error(
            ERR_SHADER_INTERPOLATION_CODE,
            "mir_shader_interpolation_code_unsupported",
            code,
        )),
    }
}

/// Decode resource kind: storage buffer `1`, runtime extent `2`.
/// Other kinds representable by `MirKernelResourceKind` have no code in this contract table.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback resource kind is selected.
pub fn resource_kind_from_code(code: u32) -> Result<MirKernelResourceKind, MirAbiError> {
    match code {
        1 => Ok(MirKernelResourceKind::StorageBuffer),
        2 => Ok(MirKernelResourceKind::RuntimeExtent),
        _ => Err(unsupported_code_error(
            ERR_SHADER_RESOURCE_KIND_CODE,
            "mir_shader_resource_kind_code_unsupported",
            code,
        )),
    }
}

/// Decode resource role: input `1`, output `2`; this is independent of read/write access.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback resource role is selected.
pub fn resource_role_from_code(code: u32) -> Result<MirKernelResourceRole, MirAbiError> {
    match code {
        1 => Ok(MirKernelResourceRole::Input),
        2 => Ok(MirKernelResourceRole::Output),
        _ => Err(unsupported_code_error(
            ERR_SHADER_RESOURCE_ROLE_CODE,
            "mir_shader_resource_role_code_unsupported",
            code,
        )),
    }
}

/// Decode resource access: read `1`, write `2`, read/write `3`.
///
/// # Errors
/// Returns a table-specific `MirAbiError` for any unlisted code, with its decimal value in
/// `detail`. No fallback resource access is selected.
pub fn resource_access_from_code(code: u32) -> Result<MirKernelResourceAccess, MirAbiError> {
    match code {
        1 => Ok(MirKernelResourceAccess::Read),
        2 => Ok(MirKernelResourceAccess::Write),
        3 => Ok(MirKernelResourceAccess::ReadWrite),
        _ => Err(unsupported_code_error(
            ERR_SHADER_RESOURCE_ACCESS_CODE,
            "mir_shader_resource_access_code_unsupported",
            code,
        )),
    }
}

/// Copy a vertex attribute's ABI fields and clone its optional source name into reflection.
///
/// Fact provenance is omitted. No offset/stride, location, or format/device validation occurs;
/// `None` names stay unnamed. The input remains unchanged and the result owns its name.
#[must_use]
pub fn vertex_input_reflection_from_shader_contract(
    attribute: &ShaderVertexAttribute,
) -> MirVertexInputReflection {
    MirVertexInputReflection {
        source_name: attribute.semantic.clone(),
        location: attribute.location,
        format: attribute.format,
        step_mode: attribute.step_mode,
        offset_bytes: attribute.offset_bytes,
        stride_bytes: attribute.stride_bytes,
        role: attribute.role,
    }
}

/// Copy a varying's ABI fields and clone its source label into owned reflection.
/// Provenance is omitted; cross-stage agreement and duplicate locations are not checked here.
#[must_use]
pub fn varying_reflection_from_shader_contract(varying: &ShaderVarying) -> MirVaryingReflection {
    MirVaryingReflection {
        source_name: varying.semantic.clone(),
        location: varying.location,
        format: varying.format,
        interpolation: varying.interpolation,
        role: varying.role,
    }
}

/// Copy a fragment output's location, value format, and role into reflection.
/// The source label and provenance are deliberately omitted; no attachment compatibility or
/// duplicate-location check is performed.
#[must_use]
pub fn fragment_output_reflection_from_shader_contract(
    output: &ShaderFragmentOutput,
) -> MirFragmentOutputReflection {
    MirFragmentOutputReflection {
        location: output.location,
        format: output.format,
        role: output.role,
    }
}

/// Project a resource binding without consulting a layout table or validating its slot.
///
/// Byte length is `element_count.saturating_mul(element_byte_width)`: overflow becomes
/// `u64::MAX`, not an error or an exact sizing proof. All cell facts and the optional name are
/// copied/cloned. `shape` and `source_local` are `None` because this record supplies neither;
/// these mean absent carried facts, not failed lookup. Fact provenance is omitted.
#[must_use]
pub fn resource_reflection_from_shader_contract(
    binding: &ShaderResourceBinding,
) -> MirKernelResourceReflection {
    MirKernelResourceReflection {
        group: binding.group,
        binding: binding.binding,
        kind: binding.kind,
        role: binding.role,
        access: binding.access,
        element_ty: binding.element_ty,
        element_layout: binding.element_layout,
        element_byte_width: binding.element_byte_width,
        element_count: binding.element_count,
        shape: None,
        buffer_byte_len: binding
            .element_count
            .saturating_mul(u64::from(binding.element_byte_width)),
        source_local: None,
        source_name: binding.source_name.clone(),
        class_origin: None,
        stage_io_role: binding.stage_io_role,
    }
}

/// Clone a bound parameter's slot/name and own `bound_type` as an opaque display string.
/// Neither the type spelling nor its match to the parameter is validated; provenance is
/// omitted. The caller must attach the result to an entry's `bound_resources` list.
#[must_use]
pub fn bound_resource_reflection_from_shader_contract(
    binding: &ShaderBoundResourceBinding,
    bound_type: impl Into<String>,
) -> MirBoundResourceReflection {
    MirBoundResourceReflection {
        group: binding.group,
        binding: binding.binding,
        name: binding.source_name.clone(),
        bound_type: bound_type.into(),
    }
}

/// Build a vertex-stage entry [`MirKernelReflection`] from a vertex-layout
/// contract, retaining input/resource order.
///
/// `function` belongs to the accompanying MIR program and becomes MIR provenance; `entry_name`
/// is the emitted host-visible entry spelling. Empty attributes/resources are accepted here.
/// Resources move into the result unchanged, with no slot/type check; attribute provenance is
/// dropped. Vertex-output varyings and other interfaces start empty, and compute geometry is
/// set to neutral all-one placeholders by `MirKernelReflection::vertex_entry`.
///
/// # Errors
/// Returns a `MirAbiError` when vertex-input locations repeat. This does not prove a complete
/// graphics pipeline or validate the referenced MIR function's existence.
pub fn vertex_entry_from_shader_contract(
    function: MirFunctionId,
    entry_name: impl Into<String>,
    attributes: &[ShaderVertexAttribute],
    resources: Vec<MirKernelResourceReflection>,
) -> Result<MirKernelReflection, MirAbiError> {
    let vertex_inputs = attributes
        .iter()
        .map(vertex_input_reflection_from_shader_contract)
        .collect::<Vec<_>>();
    MirKernelReflection::vertex_entry(function, entry_name, vertex_inputs, resources)
}

/// Build a source-annotation vertex-stage entry [`MirKernelReflection`] from a
/// vertex-layout contract, using `source_def` as authoritative source-only provenance.
///
/// The raw `function` field is `MirFunctionId(0)` as a placeholder, not a MIR lookup key.
/// Consult the provenance accessors to distinguish it from a real function zero. Attribute,
/// resource, ordering, and empty-list behavior match [`vertex_entry_from_shader_contract`];
/// this builder does not resolve or validate the source declaration.
///
/// # Errors
/// Returns a `MirAbiError` when vertex-input locations repeat.
pub fn source_vertex_entry_from_shader_contract(
    source_def: DefId,
    entry_name: impl Into<String>,
    attributes: &[ShaderVertexAttribute],
    resources: Vec<MirKernelResourceReflection>,
) -> Result<MirKernelReflection, MirAbiError> {
    let mut entry =
        vertex_entry_from_shader_contract(MirFunctionId(0), entry_name, attributes, resources)?;
    entry.provenance = MirKernelProvenance::SourceFunction(source_def);
    Ok(entry)
}

/// Build a fragment-stage entry [`MirKernelReflection`] from a varying +
/// fragment-output contract, retaining order within each interface list.
///
/// `function` is a MIR-program identity; `entry_name` is the host-visible entry spelling.
/// Empty interface/resource lists are allowed. Resources move unchanged and unchecked; varying
/// names are cloned, while output names and all fact provenance are omitted. Cross-stage
/// agreement is deferred to pipeline assembly. Other interfaces start empty and compute
/// geometry is neutral all-one metadata, not a draw count.
///
/// # Errors
/// Returns a `MirAbiError` for duplicate varying locations or duplicate output locations,
/// checked independently. Does not validate the MIR function or resource bindings.
pub fn fragment_entry_from_shader_contract(
    function: MirFunctionId,
    entry_name: impl Into<String>,
    varyings: &[ShaderVarying],
    fragment_outputs: &[ShaderFragmentOutput],
    resources: Vec<MirKernelResourceReflection>,
) -> Result<MirKernelReflection, MirAbiError> {
    let varying_reflections = varyings
        .iter()
        .map(varying_reflection_from_shader_contract)
        .collect::<Vec<_>>();
    let output_reflections = fragment_outputs
        .iter()
        .map(fragment_output_reflection_from_shader_contract)
        .collect::<Vec<_>>();
    MirKernelReflection::fragment_entry(
        function,
        entry_name,
        varying_reflections,
        output_reflections,
        resources,
    )
}

/// Build a source-annotation fragment-stage entry [`MirKernelReflection`] from
/// a varying + fragment-output contract with authoritative `source_def` provenance.
///
/// The raw MIR `function` is zero only as a placeholder, not an existing function reference.
/// The source declaration is not inspected. Interface/resource copying and empty-list behavior
/// match [`fragment_entry_from_shader_contract`]; no source lookup or body validation occurs.
///
/// # Errors
/// Returns a `MirAbiError` for duplicate varying locations or duplicate output locations.
pub fn source_fragment_entry_from_shader_contract(
    source_def: DefId,
    entry_name: impl Into<String>,
    varyings: &[ShaderVarying],
    fragment_outputs: &[ShaderFragmentOutput],
    resources: Vec<MirKernelResourceReflection>,
) -> Result<MirKernelReflection, MirAbiError> {
    let mut entry = fragment_entry_from_shader_contract(
        MirFunctionId(0),
        entry_name,
        varyings,
        fragment_outputs,
        resources,
    )?;
    entry.provenance = MirKernelProvenance::SourceFunction(source_def);
    Ok(entry)
}

/// Build a [`MirGraphicsPipelineReflection`] from a vertex + fragment stage
/// pair and a pipeline-state contract.
///
/// Calls `MirKernelReflection::graphics_pipeline_reflection` for stage and varying checks,
/// copies color-target order and vertex count, then overwrites topology and depth/stencil with
/// the contract's values. Vertex outputs must already be present in `vertex.varyings`; they
/// cannot be inferred from vertex attributes. Inputs are unchanged and pipeline provenance is
/// not carried into the result. Callers must provide unique varying locations in both entries;
/// pipeline assembly does not repeat the entry builders' duplicate-location checks. Resource
/// slots, attachment/output compatibility, topology, depth/stencil validity, and device limits
/// are not checked here.
///
/// # Errors
/// Returns a `MirAbiError` for wrong stages, no vertex inputs, no color targets, or incompatible
/// varyings, as defined by [`MirKernelReflection::graphics_pipeline_reflection`].
pub fn graphics_pipeline_from_shader_contract(
    vertex: &MirKernelReflection,
    fragment: &MirKernelReflection,
    pipeline: &ShaderPipelineState,
) -> Result<MirGraphicsPipelineReflection, MirAbiError> {
    let mut reflection = MirKernelReflection::graphics_pipeline_reflection(
        vertex,
        fragment,
        pipeline.vertex_count,
        &pipeline.color_target_formats,
    )?;
    reflection.primitive_topology = pipeline.topology;
    reflection.depth_stencil = pipeline.depth_stencil;
    Ok(reflection)
}

#[cfg(test)]
#[path = "shader_contract_test.rs"]
mod tests;
