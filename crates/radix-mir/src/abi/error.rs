//! Error transport and message-to-issue classification for MIR ABI construction.
//!
//! Signature, resource, launch, and reflection checks return `MirAbiError` rather than emit
//! diagnostics here. This module owns shared refusal messages and the classifier used
//! by `MirAbiError::new`; callers with a specific issue and contextual value use `with_detail`.
//! Only listed messages/prefixes receive specialized issues; all others use `mir_abi_error`.
//!
//! Construction allocates owned strings but performs no I/O, reporting, or recovery. Consumers
//! decide how to surface errors and add the phase's span, diagnostic code, and severity; none is
//! stored here. `abi::signature`, `abi::resource`, `abi::launch`, and `abi::reflection` own the
//! checks, while this module only carries their refusals. Keep classifier-sensitive message text
//! synchronized with `abi_issue`: a wording change can change issue selection even when the check
//! is unchanged. The structured issue, rather than English text, is the consumer's dispatch key.

use crate::MirScalarLayout;

/// Parameter/return type disagreement in the return-buffer signature form.
pub(crate) const ERR_KERNEL_PARAM_RETURN_MISMATCH: &str =
    "kernel parameter and return types must match";
/// An indexed-view signature requires a vacuum return; outputs are explicit resources.
pub(crate) const ERR_INDEXED_VIEW_RETURNS_VACUUM: &str = "indexed view kernel must return vacuum";
/// An indexed-view signature cannot be constructed without an input resource.
pub(crate) const ERR_INDEXED_VIEW_REQUIRES_INPUT: &str =
    "indexed view kernel requires at least one input";
/// A non-lane named builtin parameter has no recognized builtin spelling.
/// Lane parameters choose global invocation X without using their name for classification.
pub(crate) const ERR_KERNEL_BUILTIN_UNKNOWN_NAME: &str =
    "kernel builtin parameter must use a known builtin name";
/// Two parameters resolve to the same builtin, even if their spellings differ.
pub(crate) const ERR_KERNEL_BUILTIN_DUPLICATE_NAME: &str =
    "kernel builtin parameter must not repeat a builtin name";
/// A workgroup extent is zero, making dispatch division invalid.
pub(crate) const ERR_KERNEL_WORKGROUP_NONZERO: &str = "kernel workgroup size must be nonzero";
/// Resource reflection could not obtain an admissible scalar element layout.
pub(crate) const ERR_KERNEL_REFLECTION_SCALAR_ELEMENT: &str =
    "kernel reflection resource element must be scalar";
/// Builtin reflection requires a scalar input layout.
pub(crate) const ERR_KERNEL_BUILTIN_SCALAR_INPUT: &str = "kernel builtin input must be scalar";
/// Return-buffer resources disagree on element type or element count.
///
/// This form is elementwise-only. Naming the equality law and the indexed-view alternative
/// makes shape-changing matmul/reduction refusals actionable, rather than suggesting a cast.
pub(crate) const ERR_KERNEL_IO_ELEMENT_MISMATCH: &str = "kernel input and output resource element types and counts must match; the return-buffer ABI is elementwise-only — matmul and reduction kernels must use the indexed-view ABI";
/// An index parameter does not have the required scalar `u32` layout.
pub(crate) const ERR_KERNEL_INDEX_U32: &str = "kernel index parameter must be u32";
/// A device-view element type could not be recovered from its layout.
pub(crate) const ERR_KERNEL_DEVICE_VIEW_ELEMENT: &str = "kernel device view element type";
/// A device-vector layout is not accepted by this buffer-parameter path.
pub(crate) const ERR_KERNEL_VECTOR_PARAM: &str = "kernel vector param";
/// A device-matrix layout is not accepted as a kernel parameter or return.
pub(crate) const ERR_KERNEL_MATRIX_PARAM: &str = "kernel matrix param";
/// An aggregate layout is not accepted by this buffer-resource path.
pub(crate) const ERR_KERNEL_AGGREGATE_LAYOUT: &str = "kernel aggregate layout";
/// An opaque handle has no buffer element representation on this path.
pub(crate) const ERR_KERNEL_OPAQUE_LAYOUT: &str = "kernel opaque layout";
/// The multi-output form requires a non-empty tuple of device-view results.
pub(crate) const ERR_KERNEL_RESULT_TUPLE_REQUIRED: &str =
    "result-tuple kernel requires a non-empty tuple return of device-view tensors";
/// The result-tuple signature form requires at least one input parameter.
pub(crate) const ERR_KERNEL_RESULT_TUPLE_REQUIRES_INPUT: &str =
    "result-tuple kernel requires at least one input parameter";
/// A tensor resource lacks the required device-handle storage/locus combination.
pub(crate) const ERR_KERNEL_TENSOR_STORAGE_LOCUS: &str =
    "kernel tensor storage/locus requires device handle";
/// Sparse layout facts do not imply kernel support; sparse resources are refused.
pub(crate) const ERR_KERNEL_SPARSE_STORAGE: &str = "kernel sparse tensor storage is not admitted";
/// A void layout cannot supply a stored kernel element.
pub(crate) const ERR_KERNEL_VOID_SCALAR: &str = "void kernel scalar";
/// A never layout cannot supply a stored kernel element.
pub(crate) const ERR_KERNEL_NEVER_SCALAR: &str = "never kernel scalar";
/// An indexed kernel resource is not represented by a device-view layout.
pub(crate) const ERR_INDEXED_KERNEL_DEVICE_VIEW: &str =
    "indexed kernel resource must be device view";
/// Resource binding allocation cannot represent its next index in `u32`.
pub(crate) const ERR_KERNEL_RESOURCE_BINDING_OVERFLOW: &str =
    "kernel resource binding index exceeds u32";
/// A tensor-extent or guard resource cannot be associated with a tensor parameter.
pub(crate) const ERR_KERNEL_TENSOR_EXTENT_OPERAND: &str =
    "kernel TensorExtent operand must be a tensor parameter";
/// The type arena lacks the scalar `u32` type needed for extent/guard metadata.
pub(crate) const ERR_KERNEL_TENSOR_EXTENT_U32: &str =
    "kernel TensorExtent requires the u32 numeric type";
/// A device-vector layout cannot supply a tensor-buffer element count here.
pub(crate) const ERR_KERNEL_VECTOR_ELEMENT_COUNT: &str = "kernel vector element count";
/// A device-view element count could not be resolved on this path.
pub(crate) const ERR_KERNEL_DEVICE_VIEW_ELEMENT_COUNT: &str = "kernel device view element count";
/// Resource byte width or total byte length cannot be represented for reflection.
pub(crate) const ERR_KERNEL_REFLECTION_BYTE_OVERFLOW: &str =
    "kernel reflection resource byte length overflows u64";
/// Vertex input reflection repeats an already occupied location.
pub(crate) const ERR_VERTEX_INPUT_DUPLICATE_LOCATION: &str =
    "vertex input locations must be unique";
/// A vertex input format code has no supported typed representation.
pub(crate) const ERR_VERTEX_INPUT_UNSUPPORTED_FORMAT_CODE: &str =
    "unsupported Triga vertex input format code";
/// A stage repeats a varying location.
pub(crate) const ERR_VARYING_DUPLICATE_LOCATION: &str = "varying locations must be unique";
/// Fragment outputs repeat a color-output location.
pub(crate) const ERR_FRAGMENT_OUTPUT_DUPLICATE_LOCATION: &str =
    "fragment output locations must be unique";
/// A fragment varying lacks a vertex output at the same location.
pub(crate) const ERR_VARYING_FRAGMENT_WITHOUT_VERTEX: &str =
    "fragment varying has no matching vertex output";
/// Matched vertex/fragment varyings disagree on format or interpolation.
pub(crate) const ERR_VARYING_STAGE_MISMATCH: &str =
    "vertex and fragment varyings disagree on format or interpolation";
/// Pipeline assembly did not receive vertex-stage reflection.
pub(crate) const ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX: &str =
    "graphics pipeline reflection requires vertex-stage reflection";
/// Pipeline assembly did not receive fragment-stage reflection.
pub(crate) const ERR_GRAPHICS_PIPELINE_REQUIRES_FRAGMENT: &str =
    "graphics pipeline reflection requires fragment-stage reflection";
/// Pipeline assembly received no vertex input declarations.
pub(crate) const ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX_INPUTS: &str =
    "graphics pipeline reflection requires vertex inputs";
/// Pipeline assembly found incompatible vertex and fragment varying interfaces.
pub(crate) const ERR_GRAPHICS_PIPELINE_VARYING_MISMATCH: &str =
    "graphics pipeline reflection requires compatible vertex/fragment varyings";
/// Pipeline assembly received no color-target declarations.
pub(crate) const ERR_GRAPHICS_PIPELINE_REQUIRES_COLOR_TARGETS: &str =
    "graphics pipeline reflection requires at least one color target";

/// Format an atomic-parameter refusal with the scalar element spelling.
///
/// The prefix is recognized by `abi_issue`; the element name is explanatory context.
pub(crate) fn kernel_atomic_param_error(element: MirScalarLayout) -> String {
    format!(
        "kernel atomic parameters are not supported for {}",
        element.spelling()
    )
}

/// Format a refusal to count an atomic buffer element.
///
/// Unlike the parameter/reflection messages, this currently maps to `mir_abi_error`.
pub(crate) fn kernel_atomic_element_count_error(element: MirScalarLayout) -> String {
    format!(
        "kernel atomic element counts are not supported for {}",
        element.spelling()
    )
}

/// Format an atomic reflection-resource refusal with the scalar element spelling.
///
/// The prefix is recognized by `abi_issue`; no reflection data is constructed.
pub(crate) fn kernel_atomic_reflection_error(element: MirScalarLayout) -> String {
    format!(
        "kernel atomic reflection resources are not supported for {}",
        element.spelling()
    )
}

/// An ABI admission or metadata-construction failure, without diagnostic rendering.
///
/// Returned by signature, launch, resource, and reflection APIs when their representation
/// contracts cannot be met. `issue` is the machine-facing classification; `message` is
/// explanatory text. Public field construction does not validate their consistency. This is a
/// plain carrier rather than a rendered diagnostic: it has no source location and does not itself
/// stop compilation, select a fallback, or determine whether another ABI recognizer may be tried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirAbiError {
    /// Owned, unlocalized refusal reason; `new` also uses it to select `issue`.
    ///
    /// Dynamic dimensions or type spellings may be embedded in this text. Consumers should not
    /// parse it to recover missing structured context.
    pub message: String,
    /// Machine-facing issue key, or `mir_abi_error` for a message unclassified by `new`.
    ///
    /// Several refusal messages may share a key. Explicit construction accepts any static
    /// string, so this field alone does not prove that a diagnostic catalog entry exists.
    pub issue: &'static str,
    /// Optional caller-supplied context, such as a rejected scalar spelling or format code.
    ///
    /// `None` means no separate detail was supplied, not that the cause is unknown. `Some`
    /// is stored verbatim, including an empty string; its interpretation depends on `issue`.
    pub detail: Option<String>,
}

impl MirAbiError {
    /// Own a refusal message and classify it using `abi_issue`, with no separate detail.
    ///
    /// Unknown text, including an empty string, is accepted with the generic issue. This is
    /// classification, not validation of the refusal or a diagnostic-catalog lookup. `detail`
    /// is always `None`; this constructor does not extract context from formatted messages.
    pub(crate) fn new(message: impl Into<String>) -> Self {
        let message = message.into();
        let issue = abi_issue(&message);
        Self {
            message,
            issue,
            detail: None,
        }
    }

    /// Store an explicit issue and detail without consulting the message classifier.
    ///
    /// The caller must choose a matching issue/detail convention. No consistency checks,
    /// catalog lookup, or normalization are performed; an empty issue is accepted, and `detail`
    /// is always `Some`, even for empty text.
    pub(crate) fn with_detail(
        message: impl Into<String>,
        issue: &'static str,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            message: message.into(),
            issue,
            detail: Some(detail.into()),
        }
    }
}

/// Classify exact refusal messages and selected dynamic-message prefixes.
///
/// This intentionally covers only some refusals: adding a constant does not give it a distinct
/// issue automatically. Unrecognized messages, including atomic element-count failures, retain
/// `mir_abi_error`. Checks that need an explicit issue/detail pair bypass this table. Matching is
/// case-sensitive and does not trim whitespace. Exact messages intentionally coexist with narrow
/// prefix/substring rules for refusals containing operand shapes or resource counts.
fn abi_issue(message: &str) -> &'static str {
    if message == ERR_KERNEL_BUILTIN_DUPLICATE_NAME {
        "mir_kernel_builtin_duplicate_name"
    } else if message == crate::tensor_type::ZERO_LITERAL_DIM_MESSAGE {
        "mir_kernel_tensor_zero_extent"
    } else if message == crate::tensor_type::DIM_PRODUCT_OVERFLOW_MESSAGE {
        "mir_kernel_tensor_element_count_overflow"
    } else if message == crate::tensor_type::DIM_PRODUCT_RUNTIME_MARKER_COLLISION_MESSAGE {
        "mir_kernel_tensor_element_count_runtime_marker_collision"
    } else if message == ERR_KERNEL_WORKGROUP_NONZERO {
        "mir_kernel_workgroup_nonzero"
    } else if message == ERR_KERNEL_TENSOR_STORAGE_LOCUS {
        "mir_kernel_tensor_storage_locus_unsupported"
    } else if message == ERR_KERNEL_SPARSE_STORAGE {
        "mir_kernel_sparse_storage_unsupported"
    } else if message == ERR_KERNEL_REFLECTION_BYTE_OVERFLOW {
        "mir_kernel_reflection_byte_length_overflow"
    } else if message == ERR_INDEXED_KERNEL_DEVICE_VIEW {
        "mir_indexed_kernel_resource_not_device_view"
    } else if message == ERR_KERNEL_TENSOR_EXTENT_OPERAND {
        "mir_kernel_tensor_extent_operand"
    } else if message == ERR_KERNEL_TENSOR_EXTENT_U32 {
        "mir_kernel_tensor_extent_u32_missing"
    } else if message == ERR_KERNEL_RESOURCE_BINDING_OVERFLOW {
        "mir_kernel_resource_binding_overflow"
    } else if message == ERR_KERNEL_RESULT_TUPLE_REQUIRED {
        "mir_kernel_result_tuple_required"
    } else if message == ERR_KERNEL_RESULT_TUPLE_REQUIRES_INPUT {
        "mir_kernel_result_tuple_requires_input"
    } else if message.starts_with("kernel atomic parameters are not supported for ") {
        "mir_kernel_atomic_parameters_unsupported"
    } else if message.starts_with("kernel atomic reflection resources are not supported for ") {
        "mir_kernel_atomic_reflection_resources_unsupported"
    } else if message == ERR_KERNEL_MATRIX_PARAM {
        "mir_kernel_matrix_param_unsupported"
    } else if message == ERR_VERTEX_INPUT_DUPLICATE_LOCATION {
        "mir_vertex_input_duplicate_location"
    } else if message == ERR_VERTEX_INPUT_UNSUPPORTED_FORMAT_CODE {
        "mir_vertex_input_unsupported_format_code"
    } else if message == ERR_VARYING_DUPLICATE_LOCATION {
        "mir_varying_duplicate_location"
    } else if message == ERR_FRAGMENT_OUTPUT_DUPLICATE_LOCATION {
        "mir_fragment_output_duplicate_location"
    } else if message == ERR_VARYING_FRAGMENT_WITHOUT_VERTEX {
        "mir_varying_fragment_without_vertex"
    } else if message == ERR_VARYING_STAGE_MISMATCH {
        "mir_varying_stage_mismatch"
    } else if message == ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX {
        "mir_graphics_pipeline_requires_vertex"
    } else if message == ERR_GRAPHICS_PIPELINE_REQUIRES_FRAGMENT {
        "mir_graphics_pipeline_requires_fragment"
    } else if message == ERR_GRAPHICS_PIPELINE_REQUIRES_VERTEX_INPUTS {
        "mir_graphics_pipeline_requires_vertex_inputs"
    } else if message == ERR_GRAPHICS_PIPELINE_REQUIRES_COLOR_TARGETS {
        "mir_graphics_pipeline_requires_color_targets"
    } else if message == ERR_GRAPHICS_PIPELINE_VARYING_MISMATCH {
        "mir_graphics_pipeline_varying_mismatch"
    } else if message == ERR_KERNEL_IO_ELEMENT_MISMATCH {
        "mir_kernel_io_element_mismatch"
    } else if message.starts_with("kernel storage-buffer count ") {
        "mir_kernel_storage_buffer_limit"
    } else if message.starts_with("kernel device view rank ") {
        "mir_kernel_device_view_rank_unsupported"
    } else if message.starts_with("transpose dispatch contract requires a rank-2 tensor operand") {
        "mir_transpose_contract_rank_unsupported"
    } else if message.starts_with("packed kernel layout must be an admitted GGML type id") {
        "mir_packed_layout_ggml_type_id_unsupported"
    } else if message.starts_with("tensor-tensor add broadcast pair ")
        && message.contains("neither same-shape nor a rank extension")
    {
        "mir_broadcast_pair_not_rank_extension"
    } else {
        "mir_abi_error"
    }
}
