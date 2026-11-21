//! Driver-backed text probes and small, unvalidated MIR/ABI fixtures for integration tests.
//!
//! Compile helpers create fresh sessions with a non-explicit Latin reader default; source
//! frontmatter can select another reader. They pass `ModuleCompileRequest::default()`, so a
//! filename supplies diagnostic/embed context, not import discovery or package identities. The
//! driver may load locale packs or embedded files and evaluate build-time constants. These helpers
//! do not run emitted entry points, write artifacts, or invoke external target validators.
//!
//! Text extraction tests the output variant, not `CompileResult::success()`: matching output
//! discards diagnostics, while absent/mismatched output becomes joined code/issue/argument facts.
//! That error string can be empty if the driver supplied no diagnostics. Target-specific refusal
//! and no-output assertions belong to the calling tests, not these shared extraction helpers.
//!
//! Type helpers intern into the caller's `TypeTable`; returned IDs require that same arena.
//! Function builders use fixed synthetic identities and default zero-width test spans, with no
//! device role implied by their names and no resolver definition installed by `source: Some`.
//! They return raw MIR, not `ValidatedMir`, and permit callers to build negative cases. Layout
//! helpers explicitly install device-handle tensor layouts; reflection/launch helpers construct
//! descriptions without allocating GPU resources. Callers own validation, target classification,
//! and assertions about launch or binding behavior; ABI descriptions alone do not validate a body.

#[cfg(feature = "mir-metal")]
use crate::MetalTextOutput;
#[cfg(feature = "mir-wgsl")]
use crate::WgslTextOutput;
use crate::codegen::Target;
use crate::diagnostics::Diagnostic;
use crate::driver::ModuleCompileRequest;
use crate::driver::compile;
use crate::test_support::test_session_la;
use crate::{CompileResult, Output};

/// Format a diagnostic's optional code/issue and ordered named arguments, omitting localized prose.
///
/// Uses debug formatting for the optional identities and comma-separated `name=value` arguments.
/// Repeated names and argument order are preserved; values are not escaped, so this is test
/// failure text rather than an unambiguous serialization format.
#[must_use]
pub fn diagnostic_fact(diagnostic: &Diagnostic) -> String {
    let args = diagnostic
        .args
        .iter()
        .map(|arg| format!("{}={}", arg.name, arg.value))
        .collect::<Vec<_>>()
        .join(",");
    format!("{:?}:{:?}:{args}", diagnostic.code, diagnostic.issue())
}

/// Join diagnostic facts in input order with ` | ` for probe failure reporting.
///
/// An empty slice produces an empty string; severity and human-readable messages are omitted.
pub fn diagnostic_facts_message(diagnostics: &[Diagnostic]) -> String {
    diagnostics
        .iter()
        .map(diagnostic_fact)
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Compile in a fresh Latin-reader test session for `target`, retaining diagnostics and output.
///
/// `source` includes any frontmatter. `name` supplies diagnostic context and an existing-file
/// root for embeds; it does not trigger import discovery. The default request supplies an empty
/// import contract/provider view and no package call identities. The test session uses development
/// locale discovery with a non-explicit Latin fallback, so frontmatter can override the reader.
/// Driver failures stay in `CompileResult`; this helper neither asserts success nor executes the
/// emitted entry, though analysis/qualification may evaluate build-time constants.
#[must_use]
pub fn compile_target_result(target: Target, name: &str, source: &str) -> CompileResult {
    // The production driver retires the Metal text lane (a launch goes only
    // through KIR); the tests of the old emitter read its text through the
    // lane's test-support helper.
    #[cfg(feature = "mir-metal")]
    if target == Target::MirMetal {
        return crate::driver::metal_text_probe::compile_metal_text_probe(&test_session_la(target), name, source);
    }
    compile(&test_session_la(target), name, source, ModuleCompileRequest::default())
}

/// Compile source and extract matching WGSL, Metal, WAT, or LLVM text when enabled.
///
/// Uses the same session and source-name contract as `compile_target_result`. The output
/// variant, not `CompileResult::success`, decides extraction; diagnostics accompanying matching
/// output are not returned. Other targets are not text-extractable by this helper.
///
/// # Errors
/// Returns joined diagnostic facts if output is absent, mismatched, or not one of the supported
/// variants. The error can be empty if no diagnostics accompanied that result.
pub fn compile_target_text(target: Target, name: &str, source: &str) -> Result<String, String> {
    let result = compile_target_result(target, name, source);
    match target_code(target, result.output) {
        Some(code) => Ok(code),
        None => Err(diagnostic_facts_message(&result.diagnostics)),
    }
}

/// Require matching target text using `compile_target_text` and include diagnostic facts on failure.
///
/// # Panics
/// Panics when compilation yields no extractable text, including an unsupported extraction target.
#[must_use]
pub fn compile_target_text_or_panic(target: Target, name: &str, source: &str) -> String {
    compile_target_text(target, name, source)
        .unwrap_or_else(|message| panic!("expected {target:?} text output, got diagnostics: {message}"))
}

/// Require `CompileResult::success()` to be false and return joined diagnostic facts.
///
/// This does not assert a particular issue, severity, or absence of output; callers must pin
/// those properties separately. The string can be empty if the failed result has no diagnostics.
///
/// # Panics
/// Panics when the driver reports successful compilation.
#[must_use]
pub fn compile_target_text_expect_failure(target: Target, name: &str, source: &str) -> String {
    let result = compile_target_result(target, name, source);
    assert!(!result.success(), "expected compile failure for {name}");
    diagnostic_facts_message(&result.diagnostics)
}

/// Compile as `wgsl.fab` in a Latin-reader session and retain WGSL code and reflection.
///
/// # Errors
///
/// Returns joined diagnostic facts if matching output is missing; this can be an empty string.
#[cfg(feature = "mir-wgsl")]
pub fn compile_wgsl_text_output(source: &str) -> Result<WgslTextOutput, String> {
    compile_target_typed_output(Target::MirWgsl, "wgsl.fab", source)
}

/// Compile as `wgsl.fab` and keep only the WGSL code, discarding reflection.
///
/// # Errors
///
/// Returns joined diagnostic facts if matching output is missing; this can be an empty string.
#[cfg(feature = "mir-wgsl")]
pub fn compile_wgsl_text(source: &str) -> Result<String, String> {
    compile_wgsl_text_output(source).map(|output| output.code)
}

/// Compile as `metal.fab` in a Latin-reader session and retain Metal code and reflection.
///
/// # Errors
///
/// Returns joined diagnostic facts if matching output is missing; this can be an empty string.
#[cfg(feature = "mir-metal")]
pub fn compile_metal_text_output(source: &str) -> Result<MetalTextOutput, String> {
    compile_target_typed_output(Target::MirMetal, "metal.fab", source)
}

/// Compile as `metal.fab` with Latin reader policy and safe-kernel instrumentation enabled.
///
/// # Errors
///
/// Returns diagnostic facts when compilation does not produce Metal text output, possibly empty.
#[cfg(feature = "mir-metal")]
pub fn compile_metal_text_output_with_safe_kernels(source: &str) -> Result<MetalTextOutput, String> {
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(Target::MirMetal)
            .with_dev_locale_root()
            .with_latin_locale()
            .with_safe_kernels(),
    );
    let result = crate::driver::metal_text_probe::compile_metal_text_probe(&session, "metal.fab", source);
    match MetalTextOutput::from_output(result.output) {
        Some(output) => Ok(output),
        None => Err(diagnostic_facts_message(&result.diagnostics)),
    }
}

/// Compile as `metal.fab` and keep only the Metal code, discarding reflection.
///
/// # Errors
///
/// Returns joined diagnostic facts if matching output is missing; this can be an empty string.
#[cfg(feature = "mir-metal")]
pub fn compile_metal_text(source: &str) -> Result<String, String> {
    compile_metal_text_output(source).map(|output| output.code)
}

/// Compile as `llvm.fab` in a Latin-reader session and require LLVM text output.
///
/// # Panics
/// Panics if `compile_target_text` cannot extract LLVM text; includes diagnostic facts.
#[cfg(feature = "mir-llvm")]
#[must_use]
pub fn compile_llvm_text(source: &str) -> String {
    compile_target_text_or_panic(Target::MirLlvm, "llvm.fab", source)
}

/// Compile as `wasm.fab` in a Latin-reader session and require WAT output, without encoding it.
///
/// # Panics
/// Panics if `compile_target_text` cannot extract WAT; includes diagnostic facts.
#[cfg(feature = "mir-wasm")]
#[must_use]
pub fn compile_wasm_text(source: &str) -> String {
    compile_target_text_or_panic(Target::MirWasm, "wasm.fab", source)
}

/// Require a failed Wasm compile of `wasm.fab` and return its diagnostic facts, possibly empty.
///
/// # Panics
/// Panics if the driver reports success; callers still need to assert the intended refusal facts.
#[cfg(feature = "mir-wasm")]
#[must_use]
pub fn compile_wasm_text_error(source: &str) -> String {
    compile_target_text_expect_failure(Target::MirWasm, "wasm.fab", source)
}

/// Preserve reflection by extracting a typed target output rather than only its text.
/// A wrong or missing variant is an error even when there are no diagnostic facts to report.
/// Like text-only extraction, this deliberately does not call `CompileResult::success`; callers
/// that need a diagnostic-free compile must use `compile_target_result` and assert it separately.
#[cfg(any(feature = "mir-wgsl", feature = "mir-metal"))]
fn compile_target_typed_output<T>(target: Target, name: &str, source: &str) -> Result<T, String>
where
    T: TargetTextOutput,
{
    let result = compile_target_result(target, name, source);
    match T::from_output(result.output) {
        Some(output) => Ok(output),
        None => Err(diagnostic_facts_message(&result.diagnostics)),
    }
}

/// Extract only a feature-enabled variant matching `target`; `None` includes unsupported targets.
fn target_code(target: Target, output: Option<Output>) -> Option<String> {
    match (target, output?) {
        #[cfg(feature = "mir-wgsl")]
        (Target::MirWgsl, Output::WgslText(output)) => Some(output.code),
        #[cfg(feature = "mir-metal")]
        (Target::MirMetal, Output::MetalText(output)) => Some(output.code),
        #[cfg(feature = "mir-wasm")]
        (Target::MirWasm, Output::WasmText(output)) => Some(output.code),
        #[cfg(feature = "mir-llvm")]
        (Target::MirLlvm, Output::LlvmText(output)) => Some(output.code),
        _ => None,
    }
}

/// Narrow variant conversion used to keep typed reflection in shader probe tests.
///
/// Implementations only unwrap an output carrier; they neither require present reflection nor
/// check its consistency with the emitted source.
#[cfg(any(feature = "mir-wgsl", feature = "mir-metal"))]
trait TargetTextOutput: Sized {
    /// Consume the matching variant; `None` denotes absent output or a different output family.
    fn from_output(output: Option<Output>) -> Option<Self>;
}

#[cfg(feature = "mir-wgsl")]
impl TargetTextOutput for WgslTextOutput {
    fn from_output(output: Option<Output>) -> Option<Self> {
        match output? {
            Output::WgslText(output) => Some(output),
            _ => None,
        }
    }
}

#[cfg(feature = "mir-metal")]
impl TargetTextOutput for MetalTextOutput {
    fn from_output(output: Option<Output>) -> Option<Self> {
        match output? {
            Output::MetalText(output) => Some(output),
            _ => None,
        }
    }
}

// ============================================================================
// Shared ABI type helpers (used by abi_test, device_test, etc.)
// ============================================================================

use crate::hir::DefId;
use crate::mir::{
    MirBlock, MirBlockId, MirDeviceViewLayout, MirFunction, MirFunctionId, MirIntrinsic, MirKernelBuiltin,
    MirKernelDispatchSize, MirKernelLaunchPlan, MirKernelReflection, MirKernelResourceReflection, MirKernelShaderStage,
    MirKernelSignature, MirKernelWorkgroupCount, MirLayoutKind, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirWorkgroupSize,
};
use crate::semantic::{IndexExpr, NumericWidth, Primitive, TypeTable};
use crate::test_support::test_span;

// --- Scalar type constructors ---

/// Intern the sized `Fractus/F32` semantic type in `types`, without attaching a layout.
#[must_use]
pub fn f32_type(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Fractus, NumericWidth::F32))
}

/// Return the arena's unsized primitive `Fractus` type, not a sized `f32` cell.
///
/// Requires a normally initialized `TypeTable` with seeded primitives. The returned semantic ID
/// belongs to that table and has no explicit layout.
#[must_use]
pub fn fractus_type(types: &TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Fractus))
}

/// Intern the sized unsigned `Numerus/U32` semantic type, without attaching a layout.
#[must_use]
pub fn u32_type(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Numerus, NumericWidth::U32))
}

/// Intern an atomic cell whose element is sized `Numerus/I32` in the same arena.
///
/// The result is semantic-only; atomic storage layout and target admission are checked elsewhere.
#[must_use]
pub fn atomic_i32_type(types: &mut TypeTable) -> MirType {
    let element = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    MirType::semantic(types.atomic(element))
}

/// Intern a rank-one, four-element tensor with the requested sized numeric element.
///
/// The primitive/width pair is passed through unchanged; this helper does not check that it
/// is a meaningful numeric combination or attach a device layout.
#[must_use]
pub fn rank1_tensor_type(types: &mut TypeTable, primitive: Primitive, width: NumericWidth) -> MirType {
    let element = types.sized_numeric(primitive, width);
    let shape = types.intern_index(IndexExpr::Literal(4));
    MirType::semantic(types.tensor_with_shape(element, shape))
}

/// Intern a rank-one, four-element `f32` tensor and return `(tensor_type, element_type)`.
///
/// Both semantic IDs belong to `types`; neither carries an explicit device layout.
#[must_use]
pub fn rank1_tf32_type(types: &mut TypeTable) -> (MirType, MirType) {
    let element = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.tensor_with_shape(element, shape);
    (MirType::semantic(tensor), MirType::semantic(element))
}

// --- Place helpers ---

/// Build `local[index]` using an index read from another local in the same function.
///
/// This constructs syntax only: the caller must declare both locals, provide their types, and
/// validate the projection. No bounds proof or element type is attached.
#[must_use]
pub fn indexed_local_place(local: MirLocalId, index: MirLocalId) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(local),
        projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(index)))],
    }
}

// --- Validation context builder ---

/// Borrow `types` into a validation context and replace inferred device views with handle layouts.
///
/// Each type whose default layout is a `DeviceView` receives a row-major device handle retaining
/// its element and rank. Layout lookup failures and non-view types are silently skipped; this
/// is not a guarantee that every type has a device layout. No interner, function signatures,
/// or program validation is supplied. Layout IDs in the returned context refer to its rebuilt
/// layout table, not to a layout table retained by the caller.
///
/// # Panics
/// As with `MirValidationContext::new`, malformed type/index references can panic during default
/// layout construction, before the per-type fallible lookups that this helper skips.
#[must_use]
pub fn validation_with_device_tensor_layouts(types: &TypeTable) -> MirValidationContext<'_> {
    let mut validation = MirValidationContext::new(types);
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = crate::semantic::TypeId(index as u32);
        let Ok(layout) = validation.layouts.layout_for_type(MirType::semantic(ty)) else {
            continue;
        };
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            continue;
        };
        // Device classification needs handle-backed views rather than the default host carrier.
        // Restore the inferred element so the constructor's f32 seed cannot change tensor types.
        let mut handle = MirDeviceViewLayout::device_handle_row_major(MirScalarLayout::F32, view.rank);
        handle.element = view.element;
        validation
            .layouts
            .set_type_layout(ty, MirLayoutKind::DeviceView(handle));
    }
    validation
}

// --- Kernel function factories ---

/// Build raw function 8/source 10 with two tensor parameters and one index parameter.
///
/// Parameter locals are 0/1/2, all owned; block 0 has no statements and returns no value.
/// Types must share an arena; use a vacuum `return_ty` for a valid bare return. The function
/// has no stage/role metadata, extra storage, or validation proof. Fixed IDs must be remapped
/// before combining independent fixtures.
#[must_use]
pub fn indexed_kernel_function(tensor_ty: MirType, index_ty: MirType, return_ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(8),
        source: Some(DefId(10)),
        name: None,
        params: vec![
            MirParam { local: MirLocalId(0), name: None, ty: tensor_ty, mode: MirParamMode::Owned, span: test_span() },
            MirParam { local: MirLocalId(1), name: None, ty: tensor_ty, mode: MirParamMode::Owned, span: test_span() },
            MirParam { local: MirLocalId(2), name: None, ty: index_ty, mode: MirParamMode::Owned, span: test_span() },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
            span: test_span(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// Build raw function 9/source 11 with three tensor parameters and one index parameter.
///
/// Parameter locals are 0/1/2/3, all owned; block 0 has no statements and returns no value.
/// Types must share an arena; use a vacuum `return_ty` for a valid bare return. No role/stage
/// or validation proof is installed, and fixed IDs are not safe to concatenate across fixtures.
#[must_use]
pub fn multi_input_indexed_kernel_function(tensor_ty: MirType, index_ty: MirType, return_ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(9),
        source: Some(DefId(11)),
        name: None,
        params: vec![
            MirParam { local: MirLocalId(0), name: None, ty: tensor_ty, mode: MirParamMode::Owned, span: test_span() },
            MirParam { local: MirLocalId(1), name: None, ty: tensor_ty, mode: MirParamMode::Owned, span: test_span() },
            MirParam { local: MirLocalId(2), name: None, ty: tensor_ty, mode: MirParamMode::Owned, span: test_span() },
            MirParam { local: MirLocalId(3), name: None, ty: index_ty, mode: MirParamMode::Owned, span: test_span() },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
            span: test_span(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// Build raw identity function 7/source 9 with one owned parameter in local 3.
///
/// Block 0 returns that parameter unchanged using `ty` for both input and result. The unusual
/// local ID exercises slot identity independently of parameter order. No role or shader stage
/// is inferred, and the caller owns arena coherence, validation, and avoiding fixed-ID collisions.
#[must_use]
pub fn kernel_function(ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(7),
        source: Some(DefId(9)),
        name: None,
        params: vec![MirParam { local: MirLocalId(3), name: None, ty, mode: MirParamMode::Owned, span: test_span() }],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(3))))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: test_span(),
    }
}

// --- Statement helpers ---

/// Build a zero-argument GPU-builtin runtime call with no result destination.
///
/// `return_ty` is copied unchanged and must match the builtin in the validation context. The
/// result is deliberately discarded; constructing the statement does not check target support.
#[must_use]
pub fn gpu_builtin_statement(builtin: MirKernelBuiltin, return_ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall { intrinsic: MirIntrinsic::GpuBuiltin(builtin), args: Vec::new(), return_ty },
        },
        span: test_span(),
    }
}

// --- Setup helpers ---

/// Derive storage-buffer reflection and a launch plan for the scalar identity fixture.
///
/// Returns the owning type arena, its `f32` type, reflection named `add_one`, and the derived
/// plan with unit dimensions. Input local 3 and its returned scalar become storage-buffer ABI
/// resources; the function itself still takes/returns the scalar. The name is only a reflection
/// label: the fixture body remains identity. This describes a launch without validating the full
/// program or allocating GPU resources.
///
/// # Panics
/// Panics if signature derivation or reflection construction rejects the fixture.
#[must_use]
pub fn setup_simple_kernel_reflection_launch_plan() -> (TypeTable, MirType, MirKernelReflection, MirKernelLaunchPlan) {
    let mut types = TypeTable::new();
    let ty = f32_type(&mut types);
    let validation = validation_with_device_tensor_layouts(&types);
    let function = kernel_function(ty);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("kernel signature");
    let reflection =
        MirKernelReflection::from_signature("add_one", &signature, &validation).expect("kernel reflection");
    let launch = reflection.launch_plan();
    (types, ty, reflection, launch)
}

/// Construct a launch plan with one f32 input in group 2 and one output in group 0.
///
/// Returns the owning type arena and plan derived from hand-built compute reflection with unit
/// workgroup/dispatch dimensions. Both resources use binding 0 in their own group. Sparse,
/// out-of-order groups are intentional; the derived plan groups resources by their explicit group
/// numbers rather than vector position. No MIR body is validated and no GPU resource is created.
#[must_use]
pub fn setup_sparse_group_launch_plan() -> (TypeTable, MirKernelLaunchPlan) {
    let mut types = TypeTable::new();
    let ty = f32_type(&mut types);
    let reflection = MirKernelReflection {
        fault_sites: Vec::new(),
        lane_range_binding: None,
        slab_origin_bindings: Vec::new(),
        function: MirFunctionId(12),
        provenance: crate::mir::MirKernelProvenance::MirFunction(MirFunctionId(12)),
        entry_name: "sparse_groups".to_owned(),
        shader_stage: MirKernelShaderStage::Compute,
        varyings: Vec::new(),
        fragment_outputs: Vec::new(),
        resources: sparse_group_resources(ty),
        bound_resources: Vec::new(),
        vertex_inputs: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
    };
    let launch = reflection.launch_plan();
    (types, launch)
}

/// Input group 2 then output group 0, each binding 0 and exactly one four-byte f32 element.
///
/// No shape, source-local mapping, or stage I/O contract is attached. Keeping this order tests
/// that consumers group by explicit group identity rather than resource-vector position.
fn sparse_group_resources(element_ty: MirType) -> Vec<MirKernelResourceReflection> {
    vec![
        MirKernelResourceReflection {
            group: 2,
            binding: 0,
            kind: crate::mir::MirKernelResourceKind::StorageBuffer,
            role: crate::mir::MirKernelResourceRole::Input,
            access: crate::mir::MirKernelResourceAccess::Read,
            element_ty,
            element_layout: MirScalarLayout::F32,
            element_byte_width: 4,
            element_count: 1,
            shape: None,
            buffer_byte_len: 4,
            source_local: None,
            source_name: None,
            stage_io_role: crate::mir::ShaderStageIoRole::Other,
        },
        MirKernelResourceReflection {
            group: 0,
            binding: 0,
            kind: crate::mir::MirKernelResourceKind::StorageBuffer,
            role: crate::mir::MirKernelResourceRole::Output,
            access: crate::mir::MirKernelResourceAccess::Write,
            element_ty,
            element_layout: MirScalarLayout::F32,
            element_byte_width: 4,
            element_count: 1,
            shape: None,
            buffer_byte_len: 4,
            source_local: None,
            source_name: None,
            stage_io_role: crate::mir::ShaderStageIoRole::Other,
        },
    ]
}

// --- WebGPU probe setup (non-unit dispatch) ---

/// Construct sparse-group compute reflection with dispatch and workgroup count `(3, 2, 1)`.
///
/// Returns the owning arena, its `f32` type, and reflection with a unit-size workgroup. Resources
/// are the group-2 input/group-0 output pair, each one f32 element; no launch plan, program
/// validation, host-tool validation, or actual dispatch is performed.
#[must_use]
pub fn setup_webgpu_probe_reflection() -> (TypeTable, MirType, MirKernelReflection) {
    let mut types = TypeTable::new();
    let ty = f32_type(&mut types);
    let reflection = MirKernelReflection {
        fault_sites: Vec::new(),
        lane_range_binding: None,
        slab_origin_bindings: Vec::new(),
        function: MirFunctionId(12),
        provenance: crate::mir::MirKernelProvenance::MirFunction(MirFunctionId(12)),
        entry_name: "sparse_groups".to_owned(),
        shader_stage: MirKernelShaderStage::Compute,
        varyings: Vec::new(),
        fragment_outputs: Vec::new(),
        resources: sparse_group_resources(ty),
        bound_resources: Vec::new(),
        vertex_inputs: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 3, y: 2, z: 1 },
        workgroup_count: MirKernelWorkgroupCount { x: 3, y: 2, z: 1 },
    };
    (types, ty, reflection)
}
