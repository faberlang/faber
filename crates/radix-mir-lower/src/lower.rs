//! HIR-to-MIR lowering for one semantically analyzed module.
//!
//! `lower_analyzed_unit` reads a coherent `AnalyzedModuleApplicationView`: typed HIR, resolver,
//! type/symbol arenas, shape obligations, imports, and device/CLI/display facts from one analysis.
//! Coherence and in-bounds arena IDs are caller obligations, not checked by comparing analysis
//! stamps here. Required expression and callable types must already exist; this is not a
//! typechecker. Synthesized types and symbols extend owned clones without changing the input.
//!
//! This file coordinates context collection, callable/entry construction, monomorphization, shape
//! finalization, optional device composition, and validation. Child modules own expression
//! dispatch, statement/control, place, aggregate, and runtime-call lowering. `FunctionBuilder`
//! tracks each body's storage and control-flow frontier; unfinished blocks become `Unreachable`
//! on extraction. This file keeps its construction and body entry points; its other methods live
//! in children by concern: `params`, `entry_args`, `bindings`, `assignment`, `path`, `literal`,
//! `operator`, `zero_value`, `optional`, `emit`, `resource_scope`, and `join`.
//!
//! Success returns `LoweredMirUnit`: a `ValidatedMir` program/context plus templates and side
//! tables that package linking must preserve. Function IDs are program-local; block/local/temp IDs
//! are function-local; semantic IDs and symbols require their matching arenas. Value IDs cannot
//! carry results across blocks: joins use storage. Validation establishes MIR well-formedness, not
//! backend support or runtime-effect correctness. Generic templates are not validated instances.
//!
//! Unsupported input, missing facts, construction errors, and invalid MIR return `MirError`
//! values, never an error-bearing successful program. Bad arena references can panic rather than
//! diagnose. Optional inferred-device failures are retained separately as non-fatal rejections.
//! This module constructs data and diagnostics only: it does not read files, launch tools, render
//! diagnostics, or execute runtime calls. Semantic analysis lives in `radix-semantic`; validation
//! in `radix_mir::validate`; package merging in `radix-program`. The runner, FMIR serializer, and
//! Cranelift backend consume the resulting MIR and its companion validation context.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_pattern, walk_program};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCatch, HirConst, HirConversionTarget, HirExpression,
    HirExpressionKind, HirField, HirForMode, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal,
    HirMatchArm, HirMethod, HirNonNullKind, HirObjectField, HirObjectKey, HirOptionalChainKind, HirParamMode,
    HirPattern, HirRangeKind, HirReductionLockstep, HirStatement, HirStatementKind, HirStruct, HirTypeParam, HirUnOp,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::device::{MirDeviceFunctionMetadata, MirDeviceFunctionMetadataMap, is_public_entry};
use radix_mir::lane_op::LaneOp;
use radix_mir::validate::PatchProgramError;
use radix_mir::vector_expand::{expand_vector_ops, numeric_zero_constant};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock, MirBlockId,
    MirBuiltinEdgePolicy, MirCallee, MirCaptureMode, MirClosureCallee, MirClosureCapture, MirClosureEnvironment,
    MirClosureEnvironmentId, MirClosureValue, MirConstant, MirConversion, MirConversionFlavor, MirDeviceRole,
    MirEdgePolicy, MirFilumCoordinate, MirFilumForm, MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp, MirFunction,
    MirFunctionId, MirFunctionOrigin, MirFunctionVisibility, MirGenericBindings, MirIntrinsic, MirKernelShaderStage,
    MirKeyValueOperand, MirLaneOp, MirLayoutTable, MirLiftOp, MirLocal as MirLocalDecl, MirLocalId,
    MirMonomorphization, MirNamedOperand, MirOperand, MirOptionChainLink, MirOptionOp, MirOptionUnwrapMode, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirProvider, MirProviderKind, MirReduceOp,
    MirRuntimeCall, MirScanGroupAxis, MirScanGroupOp, MirScanOp, MirScanTotal, MirShapeBinding, MirShapeCheck,
    MirShapeExpr, MirShapeRelation, MirStatement, MirStatementKind, MirStructFieldDefaults, MirSwitchCase,
    MirSyntheticFunctionIdentity, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirTypeCheckOp,
    MirUnOp, MirValidationContext, MirValue, MirValueId, MirValueKind, MirVectorOp, ValidatedMir, dump_program,
    terminator_successors, type_contains_param,
};
use radix_semantic_core::cli::{CliDefault, CliOperand, CliOption, CliType};
use radix_semantic_core::file_interface::InterfaceConstValue;
use radix_semantic_core::{
    ConversionPair, IndexExpr, IndexId, NumericWidth, Primitive, RuntimeExtentId, RuntimeSizeBinding, ShapeRelation,
    ShapeRelationBoundary, Type, TypeId, TypeTable,
};
use radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView;
use radix_types::{AppliedArg, MirCollectionOp, MirKernelBuiltin, MirMathFunction, SemanticMutability};
use register_lift::LaneSource;
use std::sync::{Arc, Mutex};

mod aggregate;
mod async_surface;
mod axis_correspondence;
mod bounded_byte_instantiation;
mod callable;
mod carriers;
mod checked_runtime;
mod collection_higher_order;
mod list_mutation;

mod aggregate_eq;
mod context;
mod control;
mod conversio_route;
/// Straight-line pure device kernel chains fused into private kernel closures before composition.
mod device_chain_fusion;
mod discerne;
mod empty_channel;
/// HIR-shape dispatch and expression visitor hooks; operations mutate the function builder.
pub mod expr;
mod fractus_potentia;
mod item;
mod kernel_call_body;
mod kernel_eligibility;
/// Device launch-grid lowering for pre-scanned lane loops and whole-grid reductions.
pub mod lane_form;
mod point_method_range;
mod virtual_space_lane;

/// Local generic instantiation and concrete shape finalization.
pub mod monomorphize;
mod ordered_reduction;
mod proven_int_ranges;
use proven_int_ranges::ShapeLoweringFacts;
/// Generic instantiation after package identity and arena merging.
pub mod package_instantiate;
/// Addressable expression projection and nullable-place adaptation.
pub mod place;
mod projection_carrier;
mod register_lift;
/// Runtime intrinsic, provider, and synthetic-helper construction.
pub mod runtime;
mod runtime_size_carrier;
mod scan;
mod scan_device;
/// Reusable concrete space coordinate, stride, and membership descriptor over [`radix_types::SpaceDomainSpec`].
pub mod space;
mod space_mapping;
mod space_query;

pub use space::{SpaceLoweringDescriptor, SpaceLoweringRefError};
mod stmt;
mod tensor_edge;
mod tensor_lift;
mod union_dispatch;

// `FunctionBuilder` methods by concern.
mod assignment;
mod bindings;
mod emit;
mod entry_args;
mod join;
mod literal;
mod operator;
mod optional;
mod params;
mod path;
mod resource_scope;
mod state;
mod zero_value;

use context::{LoweringContextMaps, function_param_map, struct_field_map};
use expr::HirExpressionLoweringVisitor;
use item::ItemLoweringPass;
/// Package-instantiation APIs and route metadata; implemented in `package_instantiate`.
pub use package_instantiate::{
    ImportedDeviceIndex, ImportedDeviceRegistration, ImportedDeviceRoute, PackageStructMetadata,
    instantiate_merged_generic_calls, instantiate_merged_generic_calls_with_closure_environments,
    instantiate_merged_generic_calls_with_devices, instantiate_merged_generic_calls_with_devices_and_metadata,
    instantiate_merged_generic_calls_with_existing_monomorphizations,
    instantiate_merged_generic_calls_with_tensor_edge_policy,
};
use runtime::SyntheticHelperKey;
use runtime_size_carrier::ensure_runtime_scalar_parameter_indices;
use state::{
    CallableSignatureFacts, ClosureLoweringState, ControlScopeState, DeviceBodyState, FunctionStorage,
    LoweringAuxState, PatternBindingMode, ReturnTarget, SyntheticBodyOutput,
};
/// Portable tensor-policy carriers defined in `tensor_edge`, re-exported for package linking.
// Keep these public paths stable; sibling modules also use the private converter imports below.
pub use tensor_edge::{
    MirSortDirectionTemplate, MirTensorEdgeAppliedArg, MirTensorEdgePolicyMetadata, MirTensorEdgePolicyProvider,
    MirTensorEdgePolicySelector, MirTensorEdgeShapeIdentity, MirTensorEdgeTypeIdentity, MirTensorLimesTemplate,
    MirTensorPolicyDestination, MirTensorPolicyHelperTemplate, MirTensorPolicyOp, MirTensorPolicyTemplate,
};
use tensor_edge::{portable_tensor_edge_policy_providers, portable_tensor_edge_type_identity};

/// Failure after a specialized lowering path was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LoweringFailure;

/// A specialization may be inapplicable, fail after selection, or produce a value.
type LoweringProbe<T> = Option<Result<T, LoweringFailure>>;

/// A lowering or MIR-validation failure, before caller-owned diagnostic rendering.
///
/// Carries unsupported constructs, missing semantic facts, construction errors, and validation
/// failures through the same channel. Text is descriptive; `issue` identifies the failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirError {
    /// Human-readable explanation, not localized diagnostic output.
    pub message: String,
    /// Machine-readable issue; some helpers derive it from normalized detail text.
    pub issue: String,
    /// Primary source byte span; a default span denotes a failure without a specific source site.
    pub span: Span,
    /// Related definition span for composition errors; `None` when no secondary site is attached.
    pub definition_span: Option<Span>,
}

/// Why an otherwise relevant helper was not admitted to an inferred device variant.
#[derive(Debug, Clone, PartialEq)]
pub enum KernelEligibilityRejectionReason {
    /// The body failed the explicit scalar MIR representation whitelist.
    UnsupportedRepresentation,
    /// A required direct call could not be resolved to another admitted candidate.
    Dependency(MirCallee),
    /// The source function did not carry the semantic eligibility proof.
    NotProven,
    /// Neither a device-call dependency nor an eligible-scope call demanded this candidate.
    NotRequested,
    /// Optional tensor-body lowering failed; host lowering remains authoritative.
    TensorLowering(Vec<MirError>),
    /// Optional tensor variant allocation could not assign a synthetic function id.
    FunctionIdExhaustion,
    /// The tensor signature lacked the return type required to construct a variant.
    MissingReturnType,
    /// Eligibility demand had no corresponding host MIR body to clone.
    MissingHostBody,
}

/// Attributable, non-fatal reason an inferred kernel candidate was omitted.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelEligibilityRejection {
    /// Original source definition, when the candidate came from named HIR.
    pub source: Option<DefId>,
    /// Original MIR function id; absent only when no host MIR body was available.
    pub function: Option<MirFunctionId>,
    /// Primary source location for the rejected body.
    pub span: Span,
    /// Stable machine-readable rejection category and relevant edge/details.
    pub reason: KernelEligibilityRejectionReason,
}

impl From<super::fragment_instantiation::FragmentInstantiationError> for MirError {
    fn from(error: super::fragment_instantiation::FragmentInstantiationError) -> Self {
        Self {
            message: error.message(),
            issue: error.issue.to_owned(),
            span: error.span,
            definition_span: error.definition_span,
        }
    }
}

/// Expand deferred vector operations in a concrete function in place.
///
/// `types` must resolve the function's types and literal widths. Appends failures to `errors`
/// without clearing earlier entries; failed sites remain for validation to reject. Successful sites
/// may add storage or split blocks. This mutates MIR, not a validation token.
///
/// # Errors
/// Appends width, operand, arity, or operation-specific refusals as [`MirError`] values. Earlier
/// successful rewrites are not rolled back; callers must reject errors before consuming the result.
///
/// # Panics
/// Can panic if type/index IDs read during expansion are outside `types`.
pub fn expand_deferred_vector_ops(types: &TypeTable, function: &mut MirFunction, errors: &mut Vec<MirError>) {
    errors.extend(
        expand_vector_ops(types, function)
            .into_iter()
            .map(|error| MirError {
                message: error.message,
                issue: error.issue,
                span: error.span,
                definition_span: None,
            }),
    );
}

impl MirError {
    /// Unsupported-form error with an issue derived from its description.
    fn unsupported(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("unsupported MIR lowering: {what}"),
            issue: mir_lower_issue("unsupported_mir_lowering", &what),
            span,
            definition_span: None,
        }
    }

    /// A feature this crate will never support (language rule, target or ABI limit, or operator ruling).
    fn impossible(span: Span, what: impl Into<String>) -> Self {
        Self::unsupported(span, what)
    }

    /// A valid feature this crate has not implemented yet.
    ///
    /// The issue carries the `_not_yet` suffix so a caller can tell a designed gap
    /// from [`Self::impossible`], which keeps the plain `unsupported_mir_lowering` issue.
    fn not_yet(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("unsupported MIR lowering: {what}"),
            issue: format!("{}_not_yet", mir_lower_issue("unsupported_mir_lowering", &what)),
            span,
            definition_span: None,
        }
    }

    /// Missing semantic fact; lowering must not invent a replacement type.
    fn missing_type(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("missing type information for MIR lowering: {what}"),
            issue: mir_lower_issue("missing_type_information_for_mir_lowering", &what),
            span,
            definition_span: None,
        }
    }

    /// Translate invalid produced MIR into the lowering error channel.
    fn validation(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("invalid MIR: {what}"),
            issue: mir_lower_issue("invalid_mir", &what),
            span,
            definition_span: None,
        }
    }

    /// Report a source generic AIR definition without its analyzed template.
    fn missing_generic_air_template(span: Span, source: u32) -> Self {
        Self {
            message: format!("generic AIR definition #{source} has no analyzed template"),
            issue: "generic_air_template_missing".to_owned(),
            span,
            definition_span: None,
        }
    }
}

/// Build an issue suffix from lowercase ASCII alphanumerics and collapsed separators.
fn mir_lower_issue(prefix: &str, detail: &str) -> String {
    let mut issue = prefix.to_owned();
    let mut separated = false;
    for ch in detail.chars() {
        if ch.is_ascii_alphanumeric() {
            if !separated {
                issue.push('_');
            }
            issue.push(ch.to_ascii_lowercase());
            separated = true;
        } else if !issue.ends_with('_') {
            issue.push('_');
            separated = true;
        }
    }
    issue.trim_end_matches('_').to_owned()
}

fn checked_policy_marker(interner: &Interner, policy: radix_types::GenericPolicyArg) -> Option<String> {
    use radix_types::GenericPolicyArg;
    match policy {
        GenericPolicyArg::Policy(word) => Some(radix_types::spell_resolved_policy(interner.resolve(word))),
        GenericPolicyArg::Param(name) => Some(radix_types::spell_explicit_policy(interner.resolve(name))),
        GenericPolicyArg::Infer(_) => None,
    }
}

/// Validated executable MIR and the auxiliary facts needed for later linking.
///
/// Keep arena-local IDs paired with this carrier's interner and validation context. Generic source
/// templates are separate from the validated program; their mere presence is not proof that an
/// arbitrary future specialization is executable.
pub struct LoweredMirUnit<'a> {
    /// Lowering-extended symbol arena; resolves program and metadata symbols.
    pub interner: Interner,
    /// Concrete generic-instance keys and assigned function IDs; empty if none were instantiated.
    pub monomorphizations: Vec<MirMonomorphization>,
    /// Closure capture layouts, also installed in validation; empty for closure-free input.
    pub closure_environments: Vec<MirClosureEnvironment>,
    /// Explicit device role, origin, visibility, and refusal facts.
    /// Never infer these from `source == None`.
    pub device_function_metadata: MirDeviceFunctionMetadataMap,
    /// Non-fatal reasons eligible helpers were not materialized or registered.
    pub kernel_eligibility_rejections: Vec<KernelEligibilityRejection>,
    /// Generic bodies removed from executable MIR, retained for later package specializations.
    pub generic_templates: Vec<MirFunction>,
    /// Declaration-order template parameters keyed by source definition; package linking remaps the
    /// key.
    pub generic_params: Vec<(DefId, Vec<MirGenericParam>)>,
    /// Arena-independent provider identities and deferred generic `limes` sites for package
    /// linking.
    pub tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata,
    /// Program and owned type/symbol validation context accepted by
    /// `radix_mir::validate::validate_program`.
    pub validated: ValidatedMir<'a>,
    /// Primal-to-companion device relations; empty here, populated by driver-side backward
    /// materialization.
    pub companions: radix_mir::device::MirCompanionMap,
    /// Imported device routes keyed by import-item definition. Package linking joins them to merged
    /// synthetic template identities; single-module lowering only collects them.
    pub imported_device_routes: FxHashMap<DefId, Vec<ImportedDeviceRoute>>,
    /// Concrete device instances admitted by route and body channel during package instantiation.
    /// Empty on return from `lower_analyzed_unit`; package linking fills these registrations.
    pub imported_device_registrations: Vec<ImportedDeviceRegistration>,
    /// This source file's display words, used by printing functions and retained for generic
    /// templates that left executable MIR before the display table was populated.
    pub display_tokens: radix_runtime_contract::display_tokens::DisplayTokens,
}

impl<'b, 'a: 'b> From<&'b LoweredMirUnit<'a>> for radix_mir::device::MirDeviceUnitView<'b, 'a> {
    fn from(unit: &'b LoweredMirUnit<'a>) -> Self {
        Self {
            validated: &unit.validated,
            interner: &unit.interner,
            companions: &unit.companions,
            device_function_metadata: &unit.device_function_metadata,
        }
    }
}

impl LoweredMirUnit<'_> {
    /// Consume the carrier and return a replacement only after the patch passes validation.
    ///
    /// Only the program is patched; the validation context and auxiliary tables are retained. The
    /// caller must keep them consistent with changed functions and identities. The callback runs
    /// once, and successful revalidation rebuilds the token's derived function indexes. It does not
    /// update device metadata or repeat device composition checks.
    ///
    /// # Errors
    /// Returns the patch error or validation errors; the consumed carrier is not recoverable.
    ///
    /// # Panics
    /// Callback panics propagate. Introducing out-of-bounds type/index IDs or symbols can panic in
    /// validation rather than return a validation error.
    pub fn patch_program<E>(
        self,
        patch: impl FnOnce(&mut MirProgram) -> Result<(), E>,
    ) -> Result<Self, PatchProgramError<E>> {
        let Self {
            interner,
            monomorphizations,
            closure_environments,
            device_function_metadata,
            kernel_eligibility_rejections,
            generic_templates,
            generic_params,
            tensor_edge_policy_metadata,
            validated,
            companions,
            imported_device_routes,
            imported_device_registrations,
            display_tokens,
        } = self;
        let validated = validated.patch_program(patch)?;
        Ok(Self {
            interner,
            monomorphizations,
            closure_environments,
            device_function_metadata,
            kernel_eligibility_rejections,
            generic_templates,
            generic_params,
            tensor_edge_policy_metadata,
            validated,
            companions,
            imported_device_routes,
            imported_device_registrations,
            display_tokens,
        })
    }
}

impl std::fmt::Debug for LoweredMirUnit<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoweredMirUnit")
            .field("validated", &self.validated)
            .field("monomorphizations", &self.monomorphizations)
            .field("closure_environments", &self.closure_environments)
            .field("device_function_metadata", &self.device_function_metadata)
            .field("kernel_eligibility_rejections", &self.kernel_eligibility_rejections)
            .field("generic_templates", &self.generic_templates)
            .field("generic_params", &self.generic_params)
            .field("tensor_edge_policy_metadata", &self.tensor_edge_policy_metadata)
            .field("companions", &self.companions)
            .field("imported_device_registrations", &self.imported_device_registrations)
            .finish_non_exhaustive()
    }
}

/// One template parameter in source declaration order, using the carrier's arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirGenericParam {
    /// Parameter name in the lowering interner.
    pub name: Symbol,
    /// Parameter sort (`Typus`, `Magnitudo`, or `Via`).
    pub kind: radix_syntax::GenericParamKind,
    /// Formal shape witness in the matching index arena, or `None` if none was recorded. Runtime
    /// actual values stay on call operands and do not specialize the body by value.
    pub runtime_witness: Option<IndexId>,
}

/// Host/device kernel representation policy, defined by `radix_types::KernelLowering`.
pub use radix_types::KernelLowering;

/// Optional-argument metadata for a package-linked callee absent from local HIR maps.
///
/// The package caller must transplant default-expression IDs, types, and symbols into this module's
/// namespace. Entries follow callee parameter order.
#[derive(Debug, Clone)]
pub struct ImportedCallableParam {
    /// Transplanted parameter type in the caller's type table, when available.
    pub ty: Option<TypeId>,
    /// Whether omission is permitted without an explicit default expression.
    pub optional: bool,
    /// Expression evaluated at an omitted argument site; `None` means no explicit default.
    pub default: Option<HirExpression>,
}

/// Imported space method body and enclosing space type parameters transplanted
/// into the caller's HIR, type, and interner namespaces for package MIR lowering.
#[derive(Debug, Clone)]
pub struct ImportedSpaceMethod {
    /// Transplanted zero-argument expression method keyed by caller-local `method.def_id`.
    pub method: radix_hir::HirSpaceMethod,
    /// Transplanted enclosing space type parameters whose `def_id`s match any size-parameter
    /// `Path` references inside `method.body`.
    pub type_params: Vec<radix_hir::HirTypeParam>,
}

/// Caller-supplied lowering policy and CLI/import facts for the analyzed module.
///
/// `Default` selects device-form kernels, empty maps, and no CLI adapter. Map keys and payload IDs
/// must belong to the analyzed module. This does not select or prove support by a backend.
#[derive(Default)]
pub struct MirLoweringOptions {
    /// How `@ kernel` functions lower; see [`KernelLowering`].
    pub kernel_lowering: KernelLowering,
    /// Infer device variants for proven local helpers demanded by device calls or eligible scopes.
    /// Includes scalar cloning and optional tensor-body lowering; non-fatal refusals are retained
    /// in `LoweredMirUnit::kernel_eligibility_rejections`. Required device dependencies can still
    /// fail lowering. Disabled by default.
    pub infer_kernel_helpers: bool,
    /// Parsed CLI record fields keyed by the `argumenta` record type (entry and command records),
    /// so surfaces sharing a binding name do not collide. Used before descriptor defaults unless
    /// adapter mode is active; missing keys fall back, but an empty field vector is used as given.
    pub cli_parsed_record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    /// Descriptor-derived CLI fields keyed by record type. `lower_analyzed_unit` rebuilds this map
    /// from the analyzed CLI descriptor, replacing any supplied value.
    pub cli_record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    /// Use runtime-filled field temporaries instead of parsed or descriptor values. The caller's
    /// adapter must initialize those temporaries before record construction.
    pub cli_adapter_active: bool,
    /// Record type, private provider name and descriptor for native process CLI initialization.
    pub native_cli_record: Option<(TypeId, Symbol, Symbol)>,
    /// Additional native CLI records keyed by command function name symbol; each value is the
    /// record type, private provider name, and interned field descriptor the process runtime parses.
    pub native_cli_records: Arc<FxHashMap<Symbol, (TypeId, Symbol, Symbol)>>,
    /// Caller-resolved stage bindings, consulted when HIR flags yield no stage. Keys are function
    /// definitions; no stage spelling is parsed by this module.
    pub stage_bindings: Arc<FxHashMap<DefId, MirKernelShaderStage>>,
    /// Parameter-order omission/default metadata keyed by package-linked synthetic callee
    /// definition.
    pub imported_function_params: Arc<FxHashMap<DefId, Vec<ImportedCallableParam>>>,
    /// Imported space method bodies and enclosing space type parameters keyed by caller-local
    /// `SpaceMethodSpec::def_id`.
    pub imported_space_methods: Arc<FxHashMap<DefId, ImportedSpaceMethod>>,
    /// Successfully bridged AIR bodies keyed by their concrete source definition.
    pub air_forward_bodies: Arc<FxHashMap<DefId, MirFunction>>,
    /// Lower AIR-lane kernel declarations as host-callable functions.
    ///
    /// Used by backends whose host lane executes AIR tensor operations through a runtime. Other
    /// kernels retain device roles and go through the ordinary device-form lowering path.
    pub air_lanes_as_host: bool,
}

/// Canonical kernel-lowering mode shared across single-unit, merged-package,
/// external-package, and precompiled-library MIR preparation.
pub const CANONICAL_KERNEL_LOWERING: KernelLowering = KernelLowering::Device;

/// Canonical helper-inference posture shared across single-unit, merged-package,
/// external-package, and precompiled-library MIR preparation.
pub const CANONICAL_INFER_KERNEL_HELPERS: bool = true;

impl MirLoweringOptions {
    /// Canonical MIR lowering posture independent of consumer or device mode.
    #[must_use]
    pub fn canonical() -> Self {
        Self {
            kernel_lowering: CANONICAL_KERNEL_LOWERING,
            infer_kernel_helpers: CANONICAL_INFER_KERNEL_HELPERS,
            ..Self::default()
        }
    }
}

/// One named CLI record initializer field, interpreted in the lowering arenas and function storage.
#[derive(Debug, Clone, PartialEq)]
pub struct MirRuntimeRecordField {
    /// Field name in the lowering interner; must match the record type.
    pub name: Symbol,
    /// Existing operand or aggregate recipe materialized when the record is lowered.
    pub value: MirRuntimeRecordValue,
}

impl MirRuntimeRecordField {
    /// Wrap a named operand without allocating MIR storage or changing its identity.
    #[must_use]
    pub fn operand(field: MirNamedOperand) -> Self {
        Self { name: field.name, value: MirRuntimeRecordValue::Operand(field.value) }
    }
}

/// CLI field input: an existing operand or a recipe for array construction in the current function.
#[derive(Debug, Clone, PartialEq)]
pub enum MirRuntimeRecordValue {
    /// Existing operand; any storage IDs must be valid in the function that constructs the record.
    Operand(MirOperand),
    /// One array, including an empty array when `items` is empty.
    Array {
        /// Full array type in the lowering type arena, not its element type.
        ty: MirType,
        /// Array elements in result order.
        items: Vec<MirOperand>,
    },
    /// Nested arrays, used for rest byte-list operands; rows and their elements preserve order.
    Rows {
        /// Outer array type; must be `Type::Array` with each row's array type as its element.
        ty: MirType,
        /// One inner array per row; an empty vector constructs an empty outer array.
        rows: Vec<Vec<MirOperand>>,
    },
}

/// Pre-intern the f64 scalar and tensor work types used to keep composed host GELU/SiLU
/// results single-rounded.
fn ensure_activation_f64_work_types(hir: &radix_hir::HirModule, interner: &Interner, types: &mut TypeTable) {
    struct ActivationUse<'a> {
        interner: &'a Interner,
        found: bool,
    }

    impl HirVisitor for ActivationUse<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(_, method, _, args, _) = &expr.kind
                && args.is_empty()
                && matches!(self.interner.resolve(*method), "gelu" | "silu")
            {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = ActivationUse { interner, found: false };
    visitor.visit_program(hir);
    if !visitor.found {
        return;
    }
    let double = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let shapes = types
        .types()
        .iter()
        .filter_map(|ty| match ty {
            Type::Tensor(element, shape)
                if matches!(types.get(*element), Type::SizedNumeric(Primitive::Float, NumericWidth::F32)) =>
            {
                Some(*shape)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    for shape in shapes {
        types.intern(Type::Tensor(double, shape));
    }
}

/// Lower a coherent, semantically analyzed module into validated MIR.
///
/// All HIR IDs and side tables must come from the same analysis. Missing required types are errors,
/// not requests for inference. Synthesized types and symbols extend per-call owned clones; the
/// input is not mutated. Maps are collected before bodies, then generic instances and shapes are
/// finalized before layouts and validation. Device form additionally composes helper fragments.
/// Success includes the executable proof token and separate linking metadata; it is not a guarantee
/// that every backend can execute the result. No I/O is performed.
///
/// # Errors
/// Returns accumulated body errors, or errors from the first failing later phase: generic/shape
/// finalization, device instantiation/composition, or validation. A corrupt type snapshot fails
/// before body lowering. No partially lowered carrier is returned. Optional inferred-device
/// candidates may be omitted without failing the host program; inspect the returned rejection list.
///
/// # Panics
/// Can panic on out-of-bounds type/index IDs or symbols in HIR, metadata, or options. The caller
/// must provide valid, coherent arenas; this API does not validate arbitrary recovered HIR.
pub fn lower_analyzed_unit(
    unit: AnalyzedModuleApplicationView<'_>,
    options: MirLoweringOptions,
) -> Result<LoweredMirUnit<'_>, Vec<MirError>> {
    // Lowering-owned extension arena: one clone of the analyzed table per call; every synthesized
    // shape below interns into this table, never into the unit's.
    let mut types = clone_lowering_type_table(unit)?;
    // Snapshot cloning carries only the arena. The checked generic-call bindings are arena-local
    // too, so copy them alongside; call lowering reads them to resolve a callee's size witness.
    types.resolved_generic_calls = unit.types.resolved_generic_calls.clone();
    // The scaled-view evidence is keyed by HIR identity and is not in the arena snapshot.
    types.scaled_contractions = unit.types.scaled_contractions.clone();
    // Checked space domain specs and inline refinements live on the analyzed TypeTable and must travel to MIR/CLIF.
    types.copy_space_metadata_from(unit.types);
    // Same law for the interner: lowering-added runtime and diagnostic symbols intern into this
    // clone, so the analyzed unit's interner keeps exactly the symbols upstream phases produced.
    let mut interner = unit.interner.clone();
    // The snapshot carries only the arena; the ordering-contract fact rides along for
    // monomorphization's bound dispatch.
    types.ordering_contract = unit.types.ordering_contract;
    bounded_byte_instantiation::ensure_byte_index_type(&mut types);
    scan::ensure_scan_types(unit.hir, &mut types);
    ordered_reduction::ensure_partial_types(unit.hir, &mut types);
    ensure_activation_f64_work_types(unit.hir, unit.interner, &mut types);
    async_surface::ensure_carrier_types(&mut types);
    ensure_map_iteration_array_types(&mut types);
    ensure_set_transform_snapshot_array_types(&mut types);
    ensure_conversio_vector_matrix_array_types(&mut types);
    ensure_itera_coordinate_array_types(unit.hir, &mut types);
    ensure_enum_iteration_array_types(unit.hir, &mut types);
    ensure_intervallum_iteration_array_types(unit.hir, &mut types);
    // Direct wide collection windows construct a checked, unit-step runtime index interval.
    let integer = types.primitive(Primitive::Int);
    types.intervallum(integer);
    ensure_tensor_bracket_index_array_types(unit.hir, &mut types);
    ensure_runtime_extent_shape_array_type(&mut types);
    ensure_runtime_scalar_parameter_indices(unit.hir, &mut types);
    ensure_applied_genus_self_types(unit.hir, &mut types);
    ensure_discerne_variant_member_types(unit.hir, &mut types);
    ensure_space_variant_member_types(&mut types);
    if options.kernel_lowering == KernelLowering::Device && unit_may_need_device_word_type(unit, &options) {
        lane_form::ensure_lane_word_type(&mut types);
        control::ensure_carried_stop_flag_type(&mut types);
    }
    // Resolve checked call projections while the lowering arena is still mutable.
    let mut shape_obligations = unit.shape_obligations.clone();
    for (site, relations) in &mut shape_obligations.calls {
        let Some(row) = radix_types::find_resolved_generic_call(&types.resolved_generic_calls, None, *site).cloned()
        else {
            continue;
        };
        let bindings: MirGenericBindings = row
            .bindings
            .iter()
            .filter_map(|binding| match binding.witness {
                radix_types::GenericWitness::Type(ty) => Some((binding.name, MirType::semantic(ty))),
                _ => None,
            })
            .collect();
        projection_carrier::substitute_call_assoc_size_projections(
            &mut types,
            unit.resolver,
            &mut interner,
            &bindings,
            relations,
        );
    }
    // The layout table is rebuilt after monomorphization's shape finalization so it covers the
    // concrete shapes/type graph the instances carry.
    prepare_mir_lowering_interner(&mut interner);
    // Body builders borrow both arenas. Prepare transport markers for inferred
    // and defaulted policies too, not just operands present in the syntax.
    for row in &unit.types.resolved_generic_calls {
        for binding in &row.bindings {
            if let radix_types::GenericWitness::Policy(policy) = binding.witness
                && let Some(marker) = checked_policy_marker(unit.interner, policy)
            {
                types.intern(Type::Param(interner.intern(&marker)));
            }
        }
    }
    // Descriptor defaults let CLI records lower without parsed argv. Adapter temps take priority,
    // then parsed fields keyed by record type, then these defaults.
    let cli_record_fields_by_type = cli_descriptor_record_fields_by_type(unit, &mut interner, &mut types);
    intern_applied_struct_field_types(unit, &mut types);
    for item in &unit.hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind {
            for field in &strukt.fields {
                if field.sponte && types.nullable_inner(field.ty).is_none() {
                    types.option(field.ty);
                }
            }
        }
    }
    for (_, fields, _, _) in unit.resolver.imported_file_structs() {
        for field in fields {
            if field.optional && types.nullable_inner(field.ty).is_none() {
                types.option(field.ty);
            }
        }
    }
    let empty_textus = interner.intern("");
    let diagnostics = DiagnosticSymbols {
        format_template: interner.intern("§"),
        nihil: interner.intern(&unit.display_tokens.none),
        lockstep_length_mismatch: interner.intern("iteration sources must have equal length"),
        ordo_no_member: interner.intern("no enum member has this value"),
        potentia_negative_exponent: interner.intern(radix_runtime_contract::trap::text::NEGATIVE_EXPONENT),
        numerus_division_failed: interner.intern(radix_runtime_contract::trap::text::NUMERUS_DIVISION_FAILED),
        modulus_division_failed: interner.intern(radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED),
        numerus_overflow: interner.intern(radix_runtime_contract::trap::text::NUMERUS_OVERFLOW),
        negative_shift_count: interner.intern(radix_runtime_contract::trap::text::NEGATIVE_SHIFT_COUNT),
        range_step_not_positive: interner.intern(radix_runtime_contract::trap::text::RANGE_STEP),
        map_changed_size: interner.intern(radix_runtime_contract::trap::text::MAP_CHANGED_DURING_ITERATION),
        ponde_invalid_index: interner.intern(radix_runtime_contract::tensor::ERR_PONDE_INVALID_INDEX),
        accipe_invalid_index: interner.intern(radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX),
        at_out_of_range: interner.intern("at: index out of range or key missing"),
        insert_out_of_range: interner.intern("insert: index out of range"),
        swap_out_of_range: interner.intern("swap: index out of range"),
        slice_out_of_range: interner.intern("slice_out_of_range § § §"),
        slice_view_out_of_range: interner.intern("slice_view_out_of_range § § §"),
        take_out_of_range: interner.intern("take_out_of_range § §"),
        take_last_out_of_range: interner.intern("take_last_out_of_range § §"),
        drop_out_of_range: interner.intern("drop_out_of_range § §"),
        ranged_push_past_maximum: interner.intern("list length range: push past the maximum"),
        ranged_remove_below_minimum: interner.intern("list length range: removal below the minimum"),
        bounded_push_past_capacity: interner
            .intern(radix_runtime_contract::trap::text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY),
        point_membership_failed: interner.intern("point coordinate fails space membership"),
        space_enumeration_budget: interner
            .intern("space ordinal: exceeds the bounded enumeration budget for a filtered space"),
        space_axis_duplicate_coordinate: interner.intern("space axis domain contains duplicate coordinate"),
        mapping_small_ordinal_budget: interner.intern("mapping ordinal: exceeds the 64-bit shortcut budget for an oversized output count"),
        mapping_inverse_budget: interner.intern("mapping ordinal: closure evaluation exceeds the 256 input/dense-position or 4096 result-bit budget, or uses an unsupported domain"),
        rounding_hints: [
            interner.intern("floor"),
            interner.intern("ceil"),
            interner.intern("half_even"),
            interner.intern("trunc"),
        ],
    };
    let kernel_lowering = options.kernel_lowering;
    let infer_kernel_helpers = options.infer_kernel_helpers;
    let air_lanes_as_host = options.air_lanes_as_host;
    let mut lowerer = MirLowerer {
        unit,
        shape_obligations: &shape_obligations,
        types: &types,
        interner: &interner,
        options: MirLoweringOptions { cli_record_fields_by_type, ..options },
        empty_textus,
        diagnostics,
        errors: Vec::new(),
        functions: Vec::new(),
        carried_seeds: FxHashMap::default(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        carried_ranges: Vec::new(),
        proven_int_ranges: FxHashMap::default(),
        kernel_eligibility_rejections: Vec::new(),
        grid_reduction_launch_bodies: Vec::new(),
        pending_tensor_limes: Arc::new(Mutex::new(Vec::new())),
        deferred_tensor_limes: Vec::new(),
        pending_sort_directions: Arc::new(Mutex::new(Vec::new())),
        deferred_sort_directions: Vec::new(),
        pending_tensor_policies: Arc::new(Mutex::new(Vec::new())),
        deferred_tensor_policies: Vec::new(),
        struct_field_types: None,
        struct_type_params: FxHashMap::default(),
    };
    lowerer.lower();

    let lowering_errors = std::mem::take(&mut lowerer.errors);
    if lowering_errors.is_empty() {
        let monomorphize::MonomorphizeOutput {
            monomorphizations,
            templates: mut generic_templates,
            generic_params,
            tensor_limes_templates,
            sort_direction_templates,
            tensor_policy_templates,
            tensor_policy_helper_templates,
            helper_seed_clones,
        } = lowerer.monomorphize();
        let monomorphization_errors = std::mem::take(&mut lowerer.errors);
        if !monomorphization_errors.is_empty() {
            return Err(monomorphization_errors);
        }
        let emitted_seeds: FxHashMap<_, _> = std::mem::take(&mut lowerer.carried_seeds)
            .into_values()
            .flatten()
            .collect();
        let functions = std::mem::take(&mut lowerer.functions);
        let mut closure_environments = std::mem::take(&mut lowerer.closure_environments);
        let mut device_function_metadata = std::mem::take(&mut lowerer.device_function_metadata);
        let mut kernel_eligibility_rejections = std::mem::take(&mut lowerer.kernel_eligibility_rejections);
        let carried_ranges = std::mem::take(&mut lowerer.carried_ranges);
        let proven_int_ranges = std::mem::take(&mut lowerer.proven_int_ranges);
        let lowering_interner = interner.clone();
        drop(lowerer);
        let mut program = MirProgram { functions };
        // Shape substitution interns the concrete shapes/types each instance carries into the
        // lowering-owned arena before layouts and validation read them back.
        finalize_lowered_shapes(
            unit,
            &interner,
            &mut types,
            &mut program,
            &monomorphizations,
            &device_function_metadata,
            &mut closure_environments,
        )?;
        empty_channel::canonicalize_specialized_errors(&types, &mut program.functions);
        if kernel_lowering == KernelLowering::Device {
            // Consume function-local identities before fragment composition alpha-renames values.
            // Generic instances clone their template's value identities during specialization.
            let mut seeds = emitted_seeds;
            for instance in &monomorphizations {
                if let Some(template) = generic_templates
                    .iter()
                    .find(|f| f.source == Some(instance.key.source))
                    && let Some(values) = seeds.get(&template.id).cloned()
                {
                    seeds.insert(instance.function, values);
                }
            }
            // A source-less helper clone reuses its source body's function-local value identities
            // but has no monomorphization row, so its seeds are copied from the helper it was
            // cloned from. Without this the clone keeps the source's narrow arithmetic and loses
            // the checked narrowing the carrier pass would insert.
            copy_helper_seed_clones(&mut seeds, &helper_seed_clones);
            carriers::carry_flagged_intermediates(&seeds, &mut types, &mut program);
            // Export already-carried templates: downstream specialization clones these bodies
            // after the emission-time value identities have gone out of scope.
            let mut templates = MirProgram { functions: generic_templates };
            carriers::carry_flagged_intermediates(&seeds, &mut types, &mut templates);
            generic_templates = templates.functions;
        }
        // Host form preserves ordinary copies/calls; only device form checks and composes
        // fragments.
        if kernel_lowering == KernelLowering::Device {
            if infer_kernel_helpers {
                kernel_eligibility_rejections.extend(kernel_eligibility::materialize(
                    unit,
                    &types,
                    &mut program,
                    &mut generic_templates,
                    &mut device_function_metadata,
                )?);
            }
            apply_device_form_lowering(
                unit,
                &types,
                &interner,
                &mut program,
                &monomorphizations,
                &mut device_function_metadata,
                &mut generic_templates,
                air_lanes_as_host,
            )?;
        } else if infer_kernel_helpers {
            kernel_eligibility_rejections.extend(kernel_eligibility::register_reference_candidates(
                unit,
                &types,
                &program,
                &mut device_function_metadata,
            ));
        }
        attach_backend_refusals(unit, &program, &mut device_function_metadata);
        // The display tokens the file holding the unit prints through: its own locale pack's words.
        let display_tokens = unit.display_tokens.clone();
        let (validated, imported_device_routes, tensor_edge_policy_providers) = build_lowering_validation(
            unit,
            program,
            types,
            &interner,
            &display_tokens,
            &closure_environments,
            carried_ranges,
            proven_int_ranges,
        )?;
        Ok(LoweredMirUnit {
            interner: lowering_interner,
            monomorphizations,
            closure_environments,
            device_function_metadata,
            kernel_eligibility_rejections,
            generic_templates,
            generic_params,
            tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata {
                providers: tensor_edge_policy_providers,
                generic_limes: tensor_limes_templates,
                generic_sorts: sort_direction_templates,
                generic_tensor_policies: tensor_policy_templates,
                generic_tensor_policy_helpers: tensor_policy_helper_templates,
            },
            validated,
            companions: radix_mir::device::MirCompanionMap::default(),
            imported_device_routes,
            imported_device_registrations: Vec::new(),
            display_tokens,
        })
    } else {
        Err(lowering_errors)
    }
}

/// Whether `unit` can reach device-only lowering paths that look up the pre-interned `u32`
/// lane/grid word or carried-step stop flag.
///
/// Skipping pre-interning on plain-host modules keeps their lowered `TypeTable` and `TypeId`
/// numbering identical under `KernelLowering::Device` and `KernelLowering::Host`.
fn unit_may_need_device_word_type(unit: AnalyzedModuleApplicationView<'_>, options: &MirLoweringOptions) -> bool {
    !unit.kernel_requirements.kernels.is_empty()
        || !unit.kernel_requirements.regions.is_empty()
        || !unit.kernel_eligibility.eligible_helpers().is_empty()
        || !options.stage_bindings.is_empty()
        || !radix_mir::device_roles_from_hir(unit.hir).is_empty()
}

/// Copy denied portable-backend reports into device metadata using each row's parent function.
/// Missing source/report rows stay unchanged; emitters can refuse without retaining semantic
/// reports.
fn attach_backend_refusals(
    unit: AnalyzedModuleApplicationView<'_>,
    program: &MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
) {
    use radix_mir::device::{MirDeviceBackend, MirKernelWidthRefusal, MirRefusedBackends};
    use radix_semantic_core::passes::kernel_requirements_report::KernelRequirementFailure;
    use radix_target::Target;

    if unit.kernel_requirements.kernels.is_empty() {
        return;
    }
    let source_of: FxHashMap<MirFunctionId, DefId> = program
        .functions
        .iter()
        .filter_map(|function| Some((function.id, function.source?)))
        .collect();
    for row in metadata.values_mut() {
        let Some(requirement) = source_of
            .get(&row.identity.parent)
            .and_then(|def_id| unit.kernel_requirements.kernel(*def_id))
        else {
            continue;
        };
        let mut refused = MirRefusedBackends::default();
        let mut width_refusal = None;
        for report in requirement
            .target_reports
            .iter()
            .filter(|report| !report.admitted)
        {
            let backend = match report.target {
                Target::MirAmd => MirDeviceBackend::Amd,
                Target::MirMetal => MirDeviceBackend::Metal,
                _ => continue,
            };
            refused = refused.with(backend);
            if width_refusal.is_none()
                && let Some(failure) = report.failures.iter().find_map(|failure| match failure {
                    KernelRequirementFailure::UnsupportedFloatWidth { span, width }
                    | KernelRequirementFailure::UnsupportedIntegerWidth { span, width } => {
                        Some(MirKernelWidthRefusal { span: *span, width: *width })
                    }
                    _ => None,
                })
            {
                width_refusal = Some(failure);
            }
        }
        row.refused_backends = refused;
        row.width_refusal = width_refusal;
    }
}

/// Pre-intern instantiated field types for every applied generic struct already present
/// in `types`, so read-only MIR lowering and validation can resolve substituted field
/// types for omitted default initializers and field projections without missing metadata.
fn intern_applied_struct_field_types(unit: AnalyzedModuleApplicationView<'_>, types: &mut TypeTable) {
    let mut struct_schemas: FxHashMap<DefId, (Vec<Symbol>, Vec<TypeId>)> = FxHashMap::default();
    for item in &unit.hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind
            && !strukt.type_params.is_empty()
        {
            let params = strukt.type_params.iter().map(|p| p.name).collect();
            let fields = strukt.fields.iter().map(|f| f.ty).collect();
            struct_schemas.insert(item.def_id, (params, fields));
        }
    }
    for (def_id, imported_fields, _, type_params) in unit.resolver.imported_file_structs() {
        if !type_params.is_empty() {
            let fields = imported_fields.iter().map(|f| f.ty).collect();
            struct_schemas
                .entry(def_id)
                .or_insert((type_params, fields));
        }
    }
    if struct_schemas.is_empty() {
        return;
    }

    let applied_structs: Vec<(DefId, Vec<radix_types::AppliedArg>)> = (0..types.type_count())
        .filter_map(|index| {
            #[expect(clippy::cast_possible_truncation, reason = "TypeId is a u32 arena index by design")]
            let id = TypeId(index as u32);
            let Type::Applied(base, args) = types.get(id) else {
                return None;
            };
            let Type::Struct(def_id) = types.get(*base) else {
                return None;
            };
            struct_schemas
                .contains_key(def_id)
                .then(|| (*def_id, args.clone()))
        })
        .collect();
    if applied_structs.is_empty() {
        return;
    }

    let index = radix_mir::generic::ExistingTypeIndex::build(types);
    for (def_id, args) in applied_structs {
        let Some((params, field_tys)) = struct_schemas.get(&def_id) else {
            continue;
        };
        if params.len() != args.len() {
            continue;
        }
        let mut type_bindings = radix_mir::MirGenericBindings::default();
        let mut shape_bindings = radix_mir::generic::MirShapeBindings::default();
        let mut policy_bindings = radix_mir::MirPolicyBindings::default();
        for (param, arg) in params.iter().zip(args.iter()) {
            match arg {
                radix_types::AppliedArg::Type(ty) => {
                    type_bindings.insert(*param, MirType::semantic(*ty));
                }
                radix_types::AppliedArg::Size(size) => {
                    shape_bindings.insert(*param, *size);
                }
                radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(sym)) => {
                    policy_bindings.insert(*param, *sym);
                }
                radix_types::AppliedArg::Policy(_) => {}
            }
        }
        for &field_ty in field_tys {
            drop(radix_mir::instantiate_generic_type_with_policies(
                types,
                MirType::semantic(field_ty),
                &type_bindings,
                &shape_bindings,
                &policy_bindings,
                Span::default(),
                &index,
            ));
        }
    }
}

/// Reconstruct an independent arena, reporting corrupt snapshots before any body is lowered.
fn clone_lowering_type_table(unit: AnalyzedModuleApplicationView<'_>) -> Result<TypeTable, Vec<MirError>> {
    TypeTable::from_snapshot(unit.types.snapshot()).map_err(|message| {
        vec![MirError {
            message: format!("MIR lowering could not clone the type arena: {message}"),
            issue: "mir_type_arena_clone_failed".to_owned(),
            span: Span::default(),
            definition_span: None,
        }]
    })
}

/// Substitute concrete instance shapes before layouts and validation inspect the final type graph.
fn finalize_lowered_shapes(
    unit: AnalyzedModuleApplicationView<'_>,
    interner: &Interner,
    types: &mut TypeTable,
    program: &mut MirProgram,
    monomorphizations: &[MirMonomorphization],
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    closure_environments: &mut [MirClosureEnvironment],
) -> Result<(), Vec<MirError>> {
    let errors = monomorphize::finalize_monomorphized_shapes_with_device_metadata(
        unit.hir,
        types,
        &mut program.functions,
        monomorphizations,
        Some(device_function_metadata),
        Some((unit.resolver, interner)),
        Some(closure_environments),
    );
    if errors.is_empty() {
        return Ok(());
    }
    Err(errors)
}

/// Copy each source-less helper's carrier seeds onto the clone specialization made of it.
///
/// A clone reproduces its source body's function-local value identities but is not a
/// monomorphization row, so nothing else in the seed map names it. Function-local IDs must not
/// leak to another function, so only the recorded `(source, clone)` pairs are copied.
fn copy_helper_seed_clones(
    seeds: &mut FxHashMap<MirFunctionId, FxHashSet<MirValueId>>,
    clones: &[(MirFunctionId, MirFunctionId)],
) {
    for (source, clone) in clones {
        if let Some(values) = seeds.get(source).cloned() {
            seeds.insert(*clone, values);
        }
    }
}

/// Lower output copies, check fragment instances, then compose helpers while retaining public
/// entries.
fn apply_device_form_lowering(
    unit: AnalyzedModuleApplicationView<'_>,
    types: &TypeTable,
    interner: &Interner,
    program: &mut MirProgram,
    monomorphizations: &[MirMonomorphization],
    device_function_metadata: &mut MirDeviceFunctionMetadataMap,
    generic_templates: &mut [MirFunction],
    air_lanes_as_host: bool,
) -> Result<(), Vec<MirError>> {
    // Composition needs all device roles, including private helpers; public entry selection is
    // separate. AIR functions on a host-runtime lane remain ordinary host-callable functions.
    let mut roles = radix_mir::device_roles_from_hir(unit.hir);
    if air_lanes_as_host {
        roles.retain(|source, _| unit.radix_lanes.lane_for(*source) != Some(radix_semantic_core::RadixLane::Air));
    }
    // `⇇` on a device function lowers as the output-buffer store the recipes already write; the
    // host keeps the storage-preserving copy. Host kernel lowering keeps the host copy for every
    // function. A generic device function is still a template here: a consumer package
    // instantiates it later from this body, so the template takes the device form too.
    for function in program
        .functions
        .iter_mut()
        .chain(generic_templates.iter_mut())
    {
        // A second lowering of a launched kernel for its device callers takes the device form
        // too, even though it has no source definition of its own.
        let call_body = device_function_metadata
            .get(&function.id)
            .is_some_and(|row| row.origin == MirFunctionOrigin::KernelCallBody);
        if call_body
            || function
                .source
                .is_some_and(|source| roles.contains_key(&source))
        {
            radix_mir::device_copy_into::lower_device_copy_into(function);
        }
    }
    // Keep public launch entries as symbols even when called internally; prune composed private
    // helpers.
    let mut launch_entries = radix_mir::device_entry_roles_from_hir(unit.hir, interner)
        .into_iter()
        .filter(|(_, role)| *role == radix_mir::MirDeviceRole::Kernel)
        .map(|(source, _)| source)
        .collect::<FxHashSet<_>>();
    if air_lanes_as_host {
        launch_entries.retain(|source| unit.radix_lanes.lane_for(*source) != Some(radix_semantic_core::RadixLane::Air));
    }
    let layouts = MirLayoutTable::from_types(types);
    // Same-module inferred helpers and explicit source helpers alike stay ordinary calls for
    // KIR to inline; semantic admission already proved them, so they are not `host_callable`.
    let inline_helpers = unit
        .kernel_eligibility
        .device_helpers(unit.hir, types, unit.resolver);
    let instantiation_errors = super::fragment_instantiation::check_with_inline_helpers(
        &program.functions,
        monomorphizations,
        &layouts,
        types,
        &roles,
        device_function_metadata,
        &inline_helpers,
    );
    if !instantiation_errors.is_empty() {
        return Err(instantiation_errors
            .into_iter()
            .map(MirError::from)
            .collect());
    }
    // Rewrite proved pure chains of device kernel calls in host bodies into private
    // kernel-of-kernels closures before composition: the region launches one kernel
    // per chain with no intermediate buffer, through the same expansion the
    // composition pass then applies to the closure's device calls.
    device_chain_fusion::fuse_pure_device_chains(program, device_function_metadata, types);
    if !instantiation_errors.is_empty() {
        return Err(instantiation_errors
            .into_iter()
            .map(MirError::from)
            .collect());
    }
    let composition_errors = super::fragment_composition::compose_keeping_template_callees(
        &mut program.functions,
        monomorphizations,
        &roles,
        device_function_metadata,
        super::fragment_composition::active_budget(),
        Some(interner),
        &launch_entries,
        &*generic_templates,
        Some(types),
    );
    if !composition_errors.is_empty() {
        return Err(composition_errors
            .into_iter()
            .map(|error| MirError {
                message: error.message(),
                issue: error.issue.to_owned(),
                span: error.span,
                definition_span: error.definition_span,
            })
            .collect());
    }
    Ok(())
}

/// The validated MIR plus the route and tensor-edge-policy tables it carries.
type LoweringValidation<'a> = (
    ValidatedMir<'a>,
    FxHashMap<DefId, Vec<ImportedDeviceRoute>>,
    Vec<MirTensorEdgePolicyProvider>,
);

/// Recollect declaration maps, align storage signatures, and install layouts/closures/display
/// facts. Transfer owned arenas into validation; return import/provider facts separately for
/// package linking.
fn build_lowering_validation<'a>(
    unit: AnalyzedModuleApplicationView<'a>,
    program: MirProgram,
    mut types: TypeTable,
    interner: &Interner,
    display_tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
    closure_environments: &[MirClosureEnvironment],
    carried_ranges: Vec<radix_mir::validate::MirCarriedRange>,
    proven_int_ranges: FxHashMap<MirFunctionId, radix_mir::MirFunctionIntRanges>,
) -> Result<LoweringValidation<'a>, Vec<MirError>> {
    let mut maps = LoweringContextMaps::collect(unit);
    async_surface::normalize_struct_field_carriers(&mut maps.validation.struct_fields, &types);
    // Specialized applied parameters retain their arguments, while field declarations remain
    // generic. Materialize their field types before layouts and immutable MIR consumers see them.
    // A recursive generic genus field never closes the substitution closure: refuse by name.
    radix_mir::class_param::materialize_applied_class_fields(
        &mut types,
        &maps.validation.struct_type_params,
        &maps.validation.struct_fields,
    )
    .map_err(|error| {
        vec![MirError {
            message: error.message(),
            issue: error.issue().to_owned(),
            span: Span::default(),
            definition_span: None,
        }]
    })?;
    // Transfer the module-owned route map exactly once rather than dropping it with the rest of the
    // walk.
    let imported_device_routes = maps.take_imported_device_routes();
    let mut validation = maps.validation;
    validation.carried_ranges = carried_ranges;
    validation.proven_int_ranges = proven_int_ranges::finalize_proven_int_ranges(&program, proven_int_ranges);
    align_function_signatures_with_mir_params(&mut validation, &program.functions);
    record_function_display_tokens(&mut validation, &program, &types, interner, display_tokens);
    validation.layouts = MirLayoutTable::from_types(&types);
    validation.closure_environments = closure_environments
        .iter()
        .map(|environment| (environment.id, environment.clone()))
        .collect();
    // Validation needs the lowering interner, not the unchanged analyzed interner: emitted
    // guard/format symbols exist only in the clone.
    validation.interner = radix_mir::MirInterner::Owned(std::sync::Arc::new(interner.clone()));
    // Ownership hand-off: the validation token takes the lowering-owned arena, so the returned unit
    // carries its own table and borrows nothing from the lowering call itself.
    let tensor_edge_policy_providers =
        portable_tensor_edge_policy_providers(unit.tensor_edge_policies, &types, interner, unit.resolver);
    let validation = validation.with_owned_types(types);
    let validated = ValidatedMir::new(program, validation).map_err(|errors| {
        errors
            .into_iter()
            .map(|error| MirError::validation(error.span, error.message))
            .collect::<Vec<_>>()
    })?;
    Ok((validated, imported_device_routes, tensor_edge_policy_providers))
}

/// Whether the intrinsic renders program output (`print`, interpolation, `nota`, `vide`, `mone`,
/// `scribe`).
fn is_print_family(intrinsic: &MirIntrinsic) -> bool {
    matches!(intrinsic, MirIntrinsic::FormatString { .. } | MirIntrinsic::FormatValue { .. })
}

/// Attach this file's display words to direct print/format sites and the explicit entry.
/// Per-function attribution survives package linking without adding locale data to every call.
fn record_function_display_tokens(
    validation: &mut MirValidationContext<'_>,
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
) {
    let entry = radix_mir::MirNames::new(program, types, interner)
        .explicit_entry_function()
        .map(|function| function.id);
    for function in &program.functions {
        if holds_print_site(function) || Some(function.id) == entry {
            validation.display_tokens.assign(function.id, tokens);
        }
    }
}

/// Whether this function directly contains a diagnostic or formatting runtime call.
///
/// Scans statements only, not transitive callees. `false` also covers empty bodies. Package linking
/// uses this for templates removed before the executable display table is filled.
#[must_use]
pub fn holds_print_site(function: &MirFunction) -> bool {
    function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
        matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if is_print_family(&call.intrinsic))
    })
}

/// Align local signature payload types with MIR slots; borrow intent is already carried by
/// parameter modes.
fn align_function_signatures_with_mir_params(validation: &mut MirValidationContext<'_>, functions: &[MirFunction]) {
    for function in functions {
        let Some(source) = function.source else {
            continue;
        };
        let Some(signature) = validation.functions.get_mut(&source) else {
            continue;
        };
        let old_return = signature.return_ty.semantic_id();
        let mut resolved = old_return;
        while let Type::Alias(_, inner) = validation.types.as_table().get(resolved) {
            resolved = *inner;
        }
        if matches!(validation.types.as_table().get(resolved), Type::PromiseFailable(_, _)) {
            signature.return_ty = function.return_ty;
        }
        for (expected, param) in signature.params.iter_mut().zip(&function.params) {
            expected.ty = param.ty;
        }
    }
}

/// Pre-intern common synthesized format/provider names into the supplied interner.
///
/// Existing symbols keep their IDs, so repeating the call is harmless. This is not an exhaustive
/// list of diagnostics: `lower_analyzed_unit` also interns locale and guard text in its own clone.
pub fn prepare_mir_lowering_interner(interner: &mut Interner) {
    // "lane" names the synthesized lane parameter of a `thread lane` reduction node
    // (`MirFilumReduceOp::filum_binder`); the directive binds no authored name.
    for template in ["", "§", "§ §", "§ § §", " ", "nihil", "processus", "argv", "lane"] {
        interner.intern(template);
    }
}

/// Build entry/command CLI defaults keyed by record type, not shared binding spellings. Missing CLI
/// metadata yields an empty map. Required scalar placeholders are rebound at runtime.
fn cli_descriptor_record_fields_by_type(
    unit: AnalyzedModuleApplicationView<'_>,
    interner: &mut Interner,
    types: &mut TypeTable,
) -> Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>> {
    let Some(cli) = unit.cli_program else {
        return Arc::new(FxHashMap::default());
    };
    let mut fields_by_type = FxHashMap::default();
    if let Some(entry_ty) = cli_entry_args_type(unit) {
        let fields = cli_descriptor_record_fields(
            interner,
            types,
            cli.global_options.iter().chain(cli.options.iter()),
            cli.global_operands.iter().chain(cli.operands.iter()),
        );
        fields_by_type.entry(entry_ty).or_insert(fields);
    }
    for command in &cli.commands {
        if command.args_binding.is_none() {
            continue;
        }
        let Some(command_ty) = cli_command_record_type(unit, command.function_symbol) else {
            continue;
        };
        let fields = cli_descriptor_record_fields(
            interner,
            types,
            cli.global_options.iter().chain(command.options.iter()),
            cli.global_operands.iter().chain(command.operands.iter()),
        );
        fields_by_type.entry(command_ty).or_insert(fields);
    }
    Arc::new(fields_by_type)
}

/// Record type of the root `incipit argumenta` local, read from the HIR entry block's
/// runtime-provided args local.
fn cli_entry_args_type(unit: AnalyzedModuleApplicationView<'_>) -> Option<TypeId> {
    let name = unit.hir.entry_args_name?;
    let entry = unit.hir.entry.as_ref()?;
    entry.statements.iter().find_map(|statement| {
        let HirStatementKind::Local(local) = &statement.kind else {
            return None;
        };
        (local.name == name && local.runtime_provided)
            .then_some(local.ty)
            .flatten()
    })
}

/// Record type of a mounted command's `argumenta` param, read from the HIR command function's
/// CLI-args parameter.
fn cli_command_record_type(unit: AnalyzedModuleApplicationView<'_>, function_symbol: Symbol) -> Option<TypeId> {
    unit.hir.items.iter().find_map(|item| {
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        (function.name == function_symbol)
            .then(|| function.cli_args.as_ref().map(|param| param.ty))
            .flatten()
    })
}

/// Build the shared-MIR `argumenta` record surface for one CLI entry point or command from the
/// normalized CLI descriptor: options first (global before local), then operands, matching
/// the HIR lowerer's entry and command argument record types.
fn cli_descriptor_record_fields<'a>(
    interner: &mut Interner,
    types: &mut TypeTable,
    options: impl Iterator<Item = &'a CliOption>,
    operands: impl Iterator<Item = &'a CliOperand>,
) -> Vec<MirRuntimeRecordField> {
    let mut fields = Vec::new();
    for option in options {
        let value = cli_option_record_value(interner, types, option);
        fields.push(MirRuntimeRecordField { name: option.binding_symbol, value });
    }
    for operand in operands {
        let value = cli_operand_record_value(interner, types, operand);
        fields.push(MirRuntimeRecordField { name: operand.binding_symbol, value });
    }
    fields
}

/// Flags use boolean defaults; lists with defaults use empty arrays for runtime rebinding. Other
/// explicit defaults use literals or placeholders; absent value options use nil.
fn cli_option_record_value(
    interner: &mut Interner,
    types: &mut TypeTable,
    option: &CliOption,
) -> MirRuntimeRecordValue {
    if option.flag {
        MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Bool(match &option.default {
            Some(CliDefault::Bool(value)) => *value,
            _ => false,
        })))
    } else if matches!(option.ty, CliType::Bytes) {
        if option.default.is_some() {
            // A defaulted bytes option is a non-optional `list<b8>`; the runtime rebinds the bytes
            // from argv.
            MirRuntimeRecordValue::Array { ty: MirType::semantic(types.octeti_list()), items: Vec::new() }
        } else {
            MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Nil))
        }
    } else if matches!(option.ty, CliType::TextList | CliType::IntList) {
        if option.default.is_some() {
            // Defaulted list options are non-optional `array(element)`; no literal list default
            // exists, so the compile-time shape is the empty array.
            let element = cli_record_base_type(types, &option.ty);
            MirRuntimeRecordValue::Array { ty: MirType::semantic(types.array(element)), items: Vec::new() }
        } else {
            MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Nil))
        }
    } else if let Some(default) = &option.default {
        MirRuntimeRecordValue::Operand(
            cli_literal_constant(interner, default).unwrap_or_else(|| cli_type_zero_operand(interner, &option.ty)),
        )
    } else {
        // Undefaulted value options are `option(value)` in the record type.
        MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Nil))
    }
}

/// List/rest operands use empty arrays; scalar defaults use literals or runtime-rebound zeros. A
/// non-rest byte operand is a single byte list, not an array of byte lists.
fn cli_operand_record_value(
    interner: &mut Interner,
    types: &mut TypeTable,
    operand: &CliOperand,
) -> MirRuntimeRecordValue {
    if matches!(operand.ty, CliType::Bytes) && !operand.rest {
        // A byte-sequence operand is one `list<b8>` array; the runtime rebinds the bytes from argv.
        MirRuntimeRecordValue::Array { ty: MirType::semantic(types.octeti_list()), items: Vec::new() }
    } else if operand.rest || matches!(operand.ty, CliType::TextList | CliType::IntList) {
        let element = cli_record_base_type(types, &operand.ty);
        MirRuntimeRecordValue::Array { ty: MirType::semantic(types.array(element)), items: Vec::new() }
    } else if let Some(default) = &operand.default {
        MirRuntimeRecordValue::Operand(
            cli_literal_constant(interner, default).unwrap_or_else(|| cli_type_zero_operand(interner, &operand.ty)),
        )
    } else {
        MirRuntimeRecordValue::Operand(cli_type_zero_operand(interner, &operand.ty))
    }
}

/// Map a CLI boundary type to the semantic primitive used as its record-field base (mirroring
/// `cli_value_type` in the HIR lowerer).
fn cli_record_base_type(types: &mut TypeTable, ty: &CliType) -> TypeId {
    match ty {
        CliType::Text | CliType::Unknown | CliType::TextList => types.primitive(Primitive::String),
        CliType::Int | CliType::IntList => types.primitive(Primitive::Int),
        CliType::Float => types.primitive(Primitive::Float),
        CliType::Bool => types.primitive(Primitive::Bool),
        CliType::Bytes => types.octeti_list(),
    }
}

/// Literal `CliDefault` → MIR constant. Non-literal defaults return `None` so callers fall back to
/// a type-shaped placeholder.
fn cli_literal_constant(interner: &mut Interner, default: &CliDefault) -> Option<MirOperand> {
    let constant = match default {
        CliDefault::Text(value) => MirConstant::String(interner.intern(value)),
        CliDefault::Integer(value) => MirConstant::Int(*value),
        CliDefault::Float(value) => MirConstant::Float(*value),
        CliDefault::Bool(value) => MirConstant::Bool(*value),
        CliDefault::Nil => MirConstant::Nil,
        CliDefault::Expr(_) => return None,
    };
    Some(MirOperand::Constant(constant))
}

/// Type-shaped zero for a required CLI operand (or non-literal default) the runtime rebinds from
/// argv.
fn cli_type_zero_operand(interner: &mut Interner, ty: &CliType) -> MirOperand {
    let constant = match ty {
        CliType::Text | CliType::Unknown => MirConstant::String(interner.intern("")),
        CliType::Int => MirConstant::Int(0),
        CliType::Float => MirConstant::Float(0.0),
        CliType::Bool => MirConstant::Bool(false),
        // List-shaped fields (including bytes, a `list<b8>`) are always array aggregates in the
        // record; a zero constant is only reachable for a non-list fallback path.
        CliType::Bytes | CliType::TextList | CliType::IntList => MirConstant::Nil,
    };
    MirOperand::Constant(constant)
}

/// Lower with default options and render validated MIR for inspection, without executing it.
///
/// # Errors
/// Forwards `lower_analyzed_unit` failures; no dump is returned on rejection.
///
/// # Panics
/// Has the same arena-validity preconditions as [`lower_analyzed_unit`].
pub fn dump_analyzed_unit(unit: AnalyzedModuleApplicationView<'_>) -> Result<String, Vec<MirError>> {
    lower_analyzed_unit(unit, MirLoweringOptions::default()).map(|lowered| dump_program(lowered.validated.program()))
}

/// Pre-intern map/ledger key/value and cursor element lists for later read-only body lowering.
fn ensure_map_iteration_array_types(types: &mut TypeTable) {
    let mut elements = FxHashSet::default();
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        match types.get(TypeId(index as u32)) {
            Type::Map(key, value) | Type::Ledger(key, value) => {
                elements.insert(*key);
                elements.insert(*value);
            }
            Type::Cursor(element) | Type::AsyncCursor(element, _) => {
                elements.insert(*element);
            }
            _ => {}
        }
    }
    for element in elements {
        types.ensure_array(element);
        // The inbound sermo receive-pull walk reads `Option(element)` per frame; a body
        // that never spells the optional frame would otherwise have no interned row
        // and the builder could not lower its loop.
        types.option(element);
    }
}

/// Pre-intern `lista<T>` for every set element type: filter/map over a `copia<T>` snapshots the
/// set into a list before indexed iteration, and a module that never spells `lista<T>` would
/// otherwise leave the snapshot carrier uninterned for the read-only body builder.
fn ensure_set_transform_snapshot_array_types(types: &mut TypeTable) {
    let mut elements = FxHashSet::default();
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        if let Type::Set(element) = types.get(TypeId(index as u32)) {
            elements.insert(*element);
        }
    }
    for element in elements {
        types.ensure_array(element);
    }
}

/// Pre-intern `lista<T>` for every vector and matrix element type: `tensor ↦ vector` and
/// `tensor ↦ matrix` conversions flatten the source into an element list before lane and cell
/// projection, and a module that never spells `lista<T>` would otherwise leave that flat carrier
/// uninterned for the read-only body builder.
fn ensure_conversio_vector_matrix_array_types(types: &mut TypeTable) {
    let mut elements = FxHashSet::default();
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        match types.get(TypeId(index as u32)) {
            Type::Vector(element, _) | Type::Matrix(element, _) => {
                elements.insert(*element);
            }
            _ => {}
        }
    }
    for element in elements {
        types.ensure_array(element);
    }
}

/// Pre-intern the numeric shape list used by byte-to-tensor conversion when any tensor extent is
/// runtime or may resolve to runtime through a size parameter; later builders cannot intern it.
fn ensure_runtime_extent_shape_array_type(types: &mut TypeTable) {
    let mut seen = FxHashSet::default();
    let has_runtime_extent = (0..types.type_count()).any(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        match types.get(TypeId(index as u32)) {
            Type::Tensor(_, shape) => {
                index_contains_runtime_extent(types, *shape, &mut seen)
                    || index_may_contain_runtime_extent(types, *shape, &mut FxHashSet::default())
            }
            _ => false,
        }
    });
    if has_runtime_extent {
        let numerus = types.primitive(Primitive::Int);
        types.ensure_array(numerus);
    }
}

/// Pre-intern `Genus<Param...>` receivers in declaration order. A bare struct receiver binds no
/// generic arguments, so method instantiation could not recover the receiver's size/type witnesses.
fn ensure_applied_genus_self_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    use radix_types::AppliedArg;

    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        if strukt.type_params.is_empty() {
            continue;
        }
        let base = types.intern(Type::Struct(item.def_id));
        let args = strukt
            .type_params
            .iter()
            .map(|param| match param.kind {
                radix_syntax::GenericParamKind::Type => AppliedArg::Type(types.intern(Type::Param(param.name))),
                radix_syntax::GenericParamKind::Size => AppliedArg::Size(size_param_index(types, param.name)),
                radix_syntax::GenericParamKind::Policy => {
                    AppliedArg::Policy(radix_types::GenericPolicyArg::Param(param.name))
                }
            })
            .collect();
        types.intern(Type::Applied(base, args));
    }
}

/// The interned `IndexExpr::Param` node for a declared size parameter, reusing an existing node so
/// shape witnesses share one identity.
fn size_param_index(types: &mut TypeTable, name: Symbol) -> IndexId {
    symbolic_size_index(types, name).unwrap_or_else(|| types.intern_index(IndexExpr::Param(name)))
}

/// Pre-intern element/coordinate lists and options needed by tensor/matrix iteration, reductions,
/// and scans.
fn ensure_itera_coordinate_array_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    struct IteraCoordinateCollector<'a> {
        types: &'a TypeTable,
        elements: FxHashSet<TypeId>,
    }

    impl HirVisitor for IteraCoordinateCollector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For { iter, .. } => {
                    self.collect_shaped_element(iter);
                }
                HirExpressionKind::ForLockstep { sources, .. } => {
                    for source in sources {
                        self.collect_shaped_element(source);
                    }
                }
                HirExpressionKind::Reduction { source, .. } | HirExpressionKind::Scan { source, .. } => {
                    self.collect_shaped_element(source);
                    self.collect_shaped_element(expr);
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    impl IteraCoordinateCollector<'_> {
        /// Look through aliases/references without evaluating the source; only shaped walks need
        /// coordinate lists. Plain vectors use their separate register representation.
        fn collect_shaped_element(&mut self, iter: &HirExpression) {
            let mut iter_ty = iter.ty;
            while let Some(ty) = iter_ty {
                match self.types.get(ty) {
                    Type::Alias(_, inner) | Type::Ref(_, inner) => iter_ty = Some(*inner),
                    Type::Tensor(element, _) | Type::Matrix(element, _) => {
                        self.elements.insert(*element);
                        break;
                    }
                    _ => break,
                }
            }
        }
    }

    let mut collector = IteraCoordinateCollector { types, elements: FxHashSet::default() };
    walk_program(&mut collector, hir);
    let elements = std::mem::take(&mut collector.elements);
    drop(collector);
    if !elements.is_empty() {
        let numerus = types.primitive(Primitive::Int);
        types.ensure_array(numerus);
        types.intern(Type::Option(numerus));
        for element in elements {
            types.ensure_array(element);
            types.intern(Type::Option(element));
        }
    }
}

/// Pre-intern lists used to materialize enum members before builders borrow the type arena
/// immutably.
fn ensure_enum_iteration_array_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    struct EnumIterationCollector<'a> {
        types: &'a TypeTable,
        elements: FxHashSet<TypeId>,
    }

    impl HirVisitor for EnumIterationCollector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::For { iter, .. } = &expr.kind
                && let Some(ty) = iter.ty
                && matches!(self.types.get(ty), Type::Enum(_))
            {
                self.elements.insert(ty);
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = EnumIterationCollector { types, elements: FxHashSet::default() };
    walk_program(&mut collector, hir);
    let elements = std::mem::take(&mut collector.elements);
    drop(collector);
    for element in elements {
        types.ensure_array(element);
    }
}

/// Pre-intern variant tag types needed for inverse queries on enum-valued space axes.
fn ensure_space_variant_member_types(types: &mut TypeTable) {
    let variants: Vec<_> = (0..types.type_count())
        .filter_map(|index| match types.get(TypeId(u32::try_from(index).ok()?)) {
            Type::Space(def) => types.space_domain(*def),
            _ => None,
        })
        .flat_map(|domain| &domain.axes)
        .filter_map(|axis| match &axis.domain {
            radix_types::SpaceAxisDomain::Values(values) => Some(values),
            _ => None,
        })
        .flatten()
        .filter_map(|value| match value {
            radix_types::SpaceAxisValue::EnumVariant(def) => Some(*def),
            _ => None,
        })
        .collect();
    for variant in variants {
        if types.find_struct(variant).is_none() {
            types.intern(Type::Struct(variant));
        }
    }
}

/// Pre-intern each discerne pattern's variant member type (`Type::Struct(variant_def)`).
///
/// Tag probes compare variant definitions, not payload equality: a NaN payload must still match
/// its own variant. No authored type need name these members. Collect before builders borrow the
/// arena read-only; local, imported, generic, and synthesized patterns all key by variant `DefId`.
/// Existing entries retain their identity.
fn ensure_discerne_variant_member_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    struct VariantPatternCollector(FxHashSet<DefId>);

    impl HirVisitor for VariantPatternCollector {
        fn visit_pattern(&mut self, pattern: &HirPattern) {
            if let HirPattern::Variant(def_id, _) = pattern {
                self.0.insert(*def_id);
            }
            walk_pattern(self, pattern);
        }
    }

    let mut collector = VariantPatternCollector(FxHashSet::default());
    walk_program(&mut collector, hir);
    for def_id in std::mem::take(&mut collector.0) {
        if types.find_struct(def_id).is_none() {
            types.intern(Type::Struct(def_id));
        }
    }
}

/// Pre-intern element lists for `itera ab` over interval values; literal ranges use direct CFG
/// lowering.
fn ensure_intervallum_iteration_array_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    struct IntervallumIterationCollector<'a> {
        types: &'a TypeTable,
        elements: FxHashSet<TypeId>,
    }

    impl HirVisitor for IntervallumIterationCollector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::For { mode, iter, .. } = &expr.kind
                && matches!(mode, HirForMode::Range)
                && !matches!(&iter.kind, HirExpressionKind::Range { .. })
                && let Some(ty) = iter.ty
                && let Type::Range(bound, _) = self.types.get(ty)
            {
                self.elements.insert(*bound);
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = IntervallumIterationCollector { types, elements: FxHashSet::default() };
    walk_program(&mut collector, hir);
    let elements = std::mem::take(&mut collector.elements);
    drop(collector);
    for element in elements {
        types.ensure_array(element);
    }
}

/// Pre-intern lists for coordinate indices and slice-axis flags absent from authored expression
/// types.
fn ensure_tensor_bracket_index_array_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    /// A range in any coordinate slot requires slice-axis flags as well as numeric indices.
    fn index_has_range(index: &HirExpression) -> bool {
        match &index.kind {
            HirExpressionKind::Range { .. } => true,
            HirExpressionKind::Array(elements) => elements.iter().any(|element| {
                matches!(
                    element,
                    HirArrayElement::Expr(slot)
                        if matches!(slot.kind, HirExpressionKind::Range { ..})
                )
            }),
            _ => false,
        }
    }

    struct TensorBracketIndexArrayCollector<'a> {
        types: &'a TypeTable,
        elements: FxHashSet<TypeId>,
    }

    impl HirVisitor for TensorBracketIndexArrayCollector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Index(object, index) = &expr.kind {
                let object_is_coordinate = object.ty.is_some_and(|ty| {
                    radix_semantic_core::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty)
                });
                let index_is_list = index
                    .ty
                    .is_some_and(|ty| radix_semantic_core::tensor_bracket::is_bracket_index_list_type(self.types, ty));
                // Ranges lack entry-list types in HIR. Slice lowering needs numeric axis entries
                // and boolean flags, but its read-only arena lookup cannot intern them later.
                if object_is_coordinate
                    && (index_has_range(index)
                        || expr.ty.is_some_and(|ty| {
                            matches!(self.types.get(self.types.peel_access_marker(ty).1), Type::Tensor(..))
                        }))
                {
                    self.elements.insert(self.types.primitive(Primitive::Int));
                    self.elements.insert(self.types.primitive(Primitive::Bool));
                }
                if object_is_coordinate
                    && !index_is_list
                    && let Some(index_ty) = index.ty
                {
                    self.elements.insert(index_ty);
                } else if object_is_coordinate
                    && !index_is_list
                    && matches!(index.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
                {
                    // AIR unrolling synthesizes integer tensor coordinates without a HIR type
                    // annotation. Their source kind fixes the ordinary `numerus` carrier, and
                    // host TensorGet still needs its one-element coordinate-list type.
                    self.elements.insert(self.types.primitive(Primitive::Int));
                }
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = TensorBracketIndexArrayCollector { types, elements: FxHashSet::default() };
    walk_program(&mut collector, hir);
    for element in collector.elements {
        types.ensure_array(element);
    }
}

/// Pre-interned runtime diagnostic/format symbols from the lowering-owned interner.
#[derive(Clone, Copy)]
struct DiagnosticSymbols {
    /// Template for rendering a single value.
    format_template: Symbol,
    /// Absent-option display text from the analyzed file's display tokens, not a hard-coded type
    /// name.
    nihil: Symbol,
    /// Lockstep `itera ex` runtime admission message: the fail-closed equal-length guard's panic
    /// text.
    lockstep_length_mismatch: Symbol,
    /// Failed `numerus ↦ Ordo` payload: no member has the value.
    ordo_no_member: Symbol,
    /// Integer `potentia` with a negative exponent: the arithmetic trap's panic text.
    potentia_negative_exponent: Symbol,
    /// Scalar division/remainder by zero: error channel / trap text.
    numerus_division_failed: Symbol,
    /// Modular-word division/remainder by zero or signed overflow: error channel / trap text.
    modulus_division_failed: Symbol,
    /// Scalar arithmetic overflow (power, shift): error channel / trap text.
    numerus_overflow: Symbol,
    /// Negative shift count: error channel / trap text.
    negative_shift_count: Symbol,
    /// A range step that is zero or negative at run time: the stride guard's panic text.
    range_step_not_positive: Symbol,
    /// Bracket store added a key to a map while a loop over it ran.
    map_changed_size: Symbol,
    /// The checked `ponde` store's out-of-range error text: the runtime-contract message the
    /// fatal index form also reports.
    ponde_invalid_index: Symbol,
    /// The checked `accipe` read's out-of-range error text.
    accipe_invalid_index: Symbol,
    /// The `at` read's (la `apud`) out-of-range index / missing key text.
    at_out_of_range: Symbol,
    insert_out_of_range: Symbol,
    swap_out_of_range: Symbol,
    /// The list `slice` window's (la `sectio`) fault payload template: the fault kind plus start,
    /// end and list length as data.
    slice_out_of_range: Symbol,
    /// `slice_view_out_of_range off end len`: a sized byte view that does not fit.
    slice_view_out_of_range: Symbol,
    /// The list `take` trim's (la `prima`) fault payload template: the fault kind plus count and
    /// list length as data.
    take_out_of_range: Symbol,
    /// The list `take_last` trim's (la `ultima`) fault payload template.
    take_last_out_of_range: Symbol,
    /// The list `drop` trim's (la `omissa`) fault payload template.
    drop_out_of_range: Symbol,
    /// A push past the maximum of a list length range.
    ranged_push_past_maximum: Symbol,
    /// A removal below the minimum of a list length range.
    ranged_remove_below_minimum: Symbol,
    /// A push at the fixed capacity of a bounded collection.
    bounded_push_past_capacity: Symbol,
    /// A runtime coordinate violates space domain or membership predicate rules.
    point_membership_failed: Symbol,
    /// A filtered wide-space ordinal lookup or count exceeded the bounded scan budget.
    space_enumeration_budget: Symbol,
    /// An unresolved symbolic space axis list domain resolved to duplicate coordinates at runtime.
    space_axis_duplicate_coordinate: Symbol,
    mapping_small_ordinal_budget: Symbol,
    mapping_inverse_budget: Symbol,
    /// Pre-interned rounding hints `[floor, ceil, half_even, trunc]` for failable float rounding.
    rounding_hints: [Symbol; 4],
}

impl DiagnosticSymbols {
    /// Placeholder sentinel symbols (`Symbol(0)`) for detached `FunctionBuilderContext::empty`.
    const fn empty() -> Self {
        Self {
            format_template: Symbol(0),
            nihil: Symbol(0),
            lockstep_length_mismatch: Symbol(0),
            ordo_no_member: Symbol(0),
            potentia_negative_exponent: Symbol(0),
            numerus_division_failed: Symbol(0),
            modulus_division_failed: Symbol(0),
            numerus_overflow: Symbol(0),
            negative_shift_count: Symbol(0),
            range_step_not_positive: Symbol(0),
            map_changed_size: Symbol(0),
            ponde_invalid_index: Symbol(0),
            accipe_invalid_index: Symbol(0),
            at_out_of_range: Symbol(0),
            insert_out_of_range: Symbol(0),
            swap_out_of_range: Symbol(0),
            slice_out_of_range: Symbol(0),
            slice_view_out_of_range: Symbol(0),
            take_out_of_range: Symbol(0),
            take_last_out_of_range: Symbol(0),
            drop_out_of_range: Symbol(0),
            ranged_push_past_maximum: Symbol(0),
            ranged_remove_below_minimum: Symbol(0),
            bounded_push_past_capacity: Symbol(0),
            point_membership_failed: Symbol(0),
            space_enumeration_budget: Symbol(0),
            space_axis_duplicate_coordinate: Symbol(0),
            mapping_small_ordinal_budget: Symbol(0),
            mapping_inverse_budget: Symbol(0),
            rounding_hints: [Symbol(0); 4],
        }
    }
}

/// Whole-module coordinator; owns emitted functions/errors while borrowing lowering-owned arenas.
struct MirLowerer<'a> {
    unit: AnalyzedModuleApplicationView<'a>,
    shape_obligations: &'a radix_semantic_core::ShapeObligationTable,
    /// Lowering-owned extension arena (a per-call clone of `unit.types` that this lowering alone
    /// extends). Every type read during the walk goes through this table so synthesized shapes
    /// resolve like analyzed ones.
    types: &'a TypeTable,
    /// Lowering-owned interner clone: like `types`, contains analyzed and synthesized identities.
    interner: &'a Interner,
    options: MirLoweringOptions,
    empty_textus: Symbol,
    diagnostics: DiagnosticSymbols,
    errors: Vec<MirError>,
    functions: Vec<MirFunction>,
    carried_seeds: FxHashMap<DefId, FxHashMap<MirFunctionId, FxHashSet<MirValueId>>>,
    carried_ranges: Vec<radix_mir::validate::MirCarriedRange>,
    proven_int_ranges: FxHashMap<MirFunctionId, radix_mir::MirFunctionIntRanges>,
    closure_environments: Vec<MirClosureEnvironment>,
    device_function_metadata: MirDeviceFunctionMetadataMap,
    kernel_eligibility_rejections: Vec<KernelEligibilityRejection>,
    /// Launched bodies whose grid result is a whole-grid reduction, as `(function, source)`.
    /// A device call needs a sequential lowering of the same body.
    grid_reduction_launch_bodies: Vec<(MirFunctionId, DefId)>,
    /// Custom policy callbacks are resolved after all source callables have MIR ids. Nested
    /// builders share this queue; final MIR carries MIDs only.
    pending_tensor_limes: Arc<Mutex<Vec<PendingTensorLimes>>>,
    /// Deferred generic policy selectors retained until each concrete generic body is cloned and
    /// its typus arguments are known.
    deferred_tensor_limes: Vec<PendingTensorLimes>,
    /// Deferred list sort direction sites recorded while lowering generic bodies with `via Dir`.
    pending_sort_directions: Arc<Mutex<Vec<PendingSortDirection>>>,
    /// Deferred list sort sites drained after body lowering for monomorphization and export.
    deferred_sort_directions: Vec<PendingSortDirection>,
    /// Deferred tensor rope/softmax policy sites recorded while lowering generic bodies with `<via>`.
    pending_tensor_policies: Arc<Mutex<Vec<PendingTensorPolicy>>>,
    /// Deferred tensor policy sites drained after body lowering for monomorphization and export.
    deferred_tensor_policies: Vec<PendingTensorPolicy>,
    /// Struct field types collected during the body-lowering walk and retained for generic
    /// monomorphization, avoiding a second HIR traversal.
    struct_field_types: Option<Arc<FxHashMap<DefId, FxHashMap<Symbol, MirType>>>>,
    /// Declaration-ordered type and size parameters for applied field witnesses.
    struct_type_params: FxHashMap<DefId, Vec<Symbol>>,
}

/// A placeholder runtime call located by function and destination until callback IDs are assigned.
#[derive(Debug, Clone, Copy)]
struct PendingTensorLimes {
    function: MirFunctionId,
    destination: MirTempId,
    dispatch: PendingTensorLimesDispatch,
    span: Span,
}

/// A placeholder `MirCollectionOp::Sort` call in a generic template awaiting its concrete
/// `via Dir` direction witness (`ascendens` / `descendens`).
#[derive(Debug, Clone)]
struct PendingSortDirection {
    function: MirFunctionId,
    destination: MirTempId,
    policy_param: Symbol,
    policy_map: Vec<(String, radix_lexer::KeywordId)>,
    span: Span,
}

/// A placeholder `.rope`, `.softmax`, `.attention`, or `.scatter` collection call in a
/// generic template awaiting its concrete `<via>` policy witness.
#[derive(Debug, Clone)]
struct PendingTensorPolicy {
    function: MirFunctionId,
    destination: MirTensorPolicyDestination,
    policy_param: Symbol,
    policy_map: Vec<(String, radix_lexer::KeywordId)>,
    op: MirTensorPolicyOp,
    span: Span,
}

/// Concrete custom callback definitions, or a generic policy type deferred until instantiation.
#[derive(Debug, Clone, Copy)]
enum PendingTensorLimesDispatch {
    Custom {
        policy_def: DefId,
        remap: DefId,
        transform: Option<DefId>,
    },
    Deferred {
        policy_type: TypeId,
    },
}

/// Callable storage/CFG plus diagnostics, generated functions, and closure/device metadata.
struct CallableLoweringParts {
    params: Vec<MirParam>,
    locals: Vec<MirLocalDecl>,
    temps: Vec<MirTemp>,
    blocks: Vec<MirBlock>,
    errors: Vec<MirError>,
    synthetics: Vec<MirFunction>,
    closure_environments: Vec<MirClosureEnvironment>,
    device_function_metadata: MirDeviceFunctionMetadataMap,
    lane_domain_local: Option<MirLocalId>,
    lane_domain_field: Option<Symbol>,
    lane_region_mode: radix_mir::device::MirThreadRegionMode,
    group_outer_axes: Option<u8>,
    hidden_size_start: Option<u32>,
    /// Whether the selected lane region is the whole-grid reduction this body returns.
    returned_grid_reduction: bool,
    carried_seeds: FxHashSet<MirValueId>,
    carried_ranges: Vec<radix_mir::validate::MirCarriedRange>,
    proven_int_ranges: radix_mir::MirFunctionIntRanges,
}

/// Capture only the coordinates materialized by an authored group head.
fn group_outer_axes(region: Option<lane_form::LaneRegion>) -> Option<u8> {
    let region = region.filter(|region| region.mode == radix_hir::HirFilumMode::Group)?;
    let (start, end) = region.coordinate_locals?;
    u8::try_from(end.0.checked_sub(start.0)?)
        .ok()
        .filter(|count| *count > 0)
}

/// Translate the selected region's execution form into device metadata.
fn thread_region_mode(region: Option<lane_form::LaneRegion>) -> radix_mir::device::MirThreadRegionMode {
    use radix_mir::device::MirThreadRegionMode;
    match region {
        Some(region) if region.head_product => MirThreadRegionMode::LaneProduct,
        Some(region) if region.mode == radix_hir::HirFilumMode::Group => MirThreadRegionMode::Group,
        _ => MirThreadRegionMode::Lane,
    }
}

/// Signature/error/device inputs for one callable; methods add a receiver before declared
/// parameters.
struct CallableLoweringConfig<'input> {
    error_ty: Option<MirType>,
    /// Authored return type; body lowering sees its MIR storage form through
    /// [`return_storage_ty`].
    declared_return_ty: TypeId,
    parent_function_id: MirFunctionId,
    device_role: Option<MirDeviceRole>,
    /// How this lowering's invocation supplies the grid a returned whole-grid reduction needs.
    lane_role: lane_form::LaneFormRole,
    target: CallableLoweringTarget<'input>,
    def_id: DefId,
    /// Whether the source body was checked as a declared kernel entry. Inferred variants may
    /// carry a kernel MIR role without having been checked under that admission context.
    kernel_slice_aliases_admitted: bool,
}

struct PrelaunchPrefixPlan {
    statements: Vec<HirStatement>,
    has_throw: bool,
    span: Span,
}

/// Whether `ty` is an immutable byte-list reference (`ref list<b8>`, `ref list<b8, size N>`,
/// or `ref bytes<size N>`) whose runtime ABI is the two-word `(kind, handle)` borrowed carrier.
pub(super) fn is_borrowed_byte_list_ref(types: &TypeTable, mut ty: TypeId) -> bool {
    let inner = loop {
        match types.get(ty) {
            Type::Alias(_, next) => ty = *next,
            Type::Ref(SemanticMutability::Immutable, inner) => break *inner,
            _ => return false,
        }
    };
    let mut referent = inner;
    loop {
        match types.get(referent) {
            Type::Alias(_, next) => referent = *next,
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                let mut elem = *element;
                loop {
                    match types.get(elem) {
                        Type::Alias(_, next) => elem = *next,
                        Type::Bits(radix_types::BitsWidth::B8) => return true,
                        _ => return false,
                    }
                }
            }
            Type::BoundedBytes { .. } => return true,
            _ => return false,
        }
    }
}

/// MIR storage form of a declared return type: access-discipline wrappers are ABI intent, not
/// stored value shape, matching the parameter/local law that slots carry the payload — except
/// immutable byte-list references (`ref list<b8>` / `ref list<b8, size N>`), which preserve
/// their reference wrapper so backends carry the two-word `(kind, handle)` borrowed ABI.
pub(super) fn return_storage_ty(types: &TypeTable, ty: TypeId) -> TypeId {
    if is_borrowed_byte_list_ref(types, ty) {
        ty
    } else {
        async_surface::carrier_storage_type(types, types.peel_access_marker(ty).1)
    }
}

/// Scalar, enum, and text parameter types that can be evaluated uniformly on the host before
/// launching a kernel.
fn is_prelaunch_scalar_param_ty(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(
                Primitive::Int | Primitive::Float | Primitive::Bool | Primitive::String | Primitive::Void,
            )
            | Type::SizedNumeric(..)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Enum(_) => return true,
            _ => return false,
        }
    }
}

/// Source body and receiver metadata needed to share free-function and method construction.
#[derive(Clone, Copy)]
enum CallableLoweringTarget<'input> {
    Function(&'input HirFunction),
    Method {
        struct_item: &'input HirItem,
        strukt: &'input HirStruct,
        method: &'input HirMethod,
        receiver_ty: TypeId,
    },
}

impl CallableLoweringTarget<'_> {
    /// The signature/body carrier both targets share: a free function, or a method's function body.
    fn hir_function(&self) -> &HirFunction {
        match self {
            Self::Function(function) => function,
            Self::Method { method, .. } => &method.func,
        }
    }
}

/// Shared callable inputs collected before any body is lowered.
///
/// Borrows whole-module maps and source fields; shared tables keep later declarations visible.
/// Constructed internally by `MirLowerer`, not an independently validated semantic snapshot.
pub struct BodyLoweringContext<'maps, 'unit> {
    context_maps: &'maps LoweringContextMaps<'unit>,
    carried_hir_ids: Arc<FxHashSet<HirId>>,
    body_tables: Arc<BodyDeclarationTables<'unit>>,
    shapes: Arc<ShapeLoweringFacts>,
    tensor_edge_policies: Arc<radix_hir::TensorEdgePolicyTable>,
    empty_textus: Symbol,
    diagnostics: DiagnosticSymbols,
}

impl<'a> MirLowerer<'a> {
    /// Collect maps before bodies so later declarations resolve; lower items, then optional entry,
    /// then resolve concrete callback placeholders once source function IDs exist.
    fn lower(&mut self) {
        let mut context_maps = LoweringContextMaps::collect_with_imported_space_methods(
            self.unit,
            Arc::clone(&self.options.imported_space_methods),
        );
        async_surface::normalize_struct_field_carriers(&mut context_maps.validation.struct_fields, self.types);
        let struct_fields = struct_field_map(self.unit);
        let struct_field_types = context_maps.validation.struct_fields.clone();
        self.struct_field_types = Some(Arc::new(struct_field_types.clone()));
        self.struct_type_params = context_maps.validation.struct_type_params.clone();
        let function_params = function_param_map(self.unit);
        let body_tables = Arc::new(BodyDeclarationTables {
            structs: struct_fields,
            struct_field_types,
            nullable_struct_fields: context_maps.validation.nullable_struct_fields.clone(),
            function_params,
            imported_function_params: Arc::clone(&self.options.imported_function_params),
        });
        let shapes = Arc::new(ShapeLoweringFacts::from_obligations(self.shape_obligations));
        let tensor_edge_policies = Arc::new(self.unit.tensor_edge_policies.clone());
        let body_ctx = BodyLoweringContext {
            context_maps: &context_maps,
            carried_hir_ids: Arc::new(
                self.unit
                    .kernel_requirements
                    .kernels
                    .iter()
                    .flat_map(|kernel| kernel.carried_intermediates.iter().copied())
                    .collect(),
            ),
            body_tables,
            shapes,
            tensor_edge_policies,
            empty_textus: self.empty_textus,
            diagnostics: self.diagnostics,
        };
        ItemLoweringPass::new(self, &body_ctx).lower_items();

        if let Some(entry) = &self.unit.hir.entry {
            self.lower_entry(entry, &body_ctx);
        }
        if self.options.infer_kernel_helpers && self.options.kernel_lowering == KernelLowering::Device {
            self.lower_inferred_tensor_variants(&body_ctx);
        }
        self.lower_kernel_call_bodies(&body_ctx);
        self.resolve_pending_tensor_limes();
    }

    /// Replace the private lowering placeholders for custom `limes` calls with callback MIDs after
    /// all source functions have been assigned IDs. Missing callback bodies or call destinations
    /// fail closed before MIR validation/serialization.
    fn resolve_pending_tensor_limes(&mut self) {
        if let Ok(mut pending_sorts) = self.pending_sort_directions.lock() {
            self.deferred_sort_directions
                .extend(pending_sorts.drain(..));
        }
        if let Ok(mut pending_policies) = self.pending_tensor_policies.lock() {
            self.deferred_tensor_policies
                .extend(pending_policies.drain(..));
        }
        let pending = if let Ok(mut pending) = self.pending_tensor_limes.lock() {
            std::mem::take(&mut *pending)
        } else {
            self.errors.push(MirError::unsupported(
                Span::default(),
                "tensor edge resolution callback queue was poisoned during lowering",
            ));
            return;
        };
        if pending.is_empty() {
            return;
        }

        let functions_by_source = self
            .functions
            .iter()
            .filter_map(|function| function.source.map(|source| (source, function.id)))
            .collect::<FxHashMap<_, _>>();
        for pending in pending {
            let PendingTensorLimesDispatch::Custom { policy_def, remap: remap_def, transform: transform_def } =
                pending.dispatch
            else {
                self.deferred_tensor_limes.push(pending);
                continue;
            };
            let Some(remap) = functions_by_source.get(&remap_def).copied() else {
                self.errors.push(MirError::unsupported(
                    pending.span,
                    "custom tensor edge resolution remap callback has no lowered function",
                ));
                continue;
            };
            let transform = match transform_def {
                Some(def_id) => {
                    if let Some(function) = functions_by_source.get(&def_id).copied() {
                        Some(function)
                    } else {
                        self.errors.push(MirError::unsupported(
                            pending.span,
                            "custom tensor edge resolution transform callback has no lowered function",
                        ));
                        continue;
                    }
                }
                None => None,
            };
            let Some(function) = self
                .functions
                .iter_mut()
                .find(|function| function.id == pending.function)
            else {
                self.errors.push(MirError::unsupported(
                    pending.span,
                    "custom tensor edge resolution call has no containing function",
                ));
                continue;
            };
            let statement = function.blocks.iter_mut().flat_map(|block| &mut block.statements).find(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall {
                        destination: Some(place),
                        call,
                    } if place.base == MirPlaceBase::Temp(pending.destination)
                        && place.projections.is_empty()
                        && matches!(&call.intrinsic, MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp)))
                )
            });
            let Some(statement) = statement else {
                self.errors.push(MirError::unsupported(
                    pending.span,
                    "custom tensor edge resolution placeholder was not found in its lowered function",
                ));
                continue;
            };
            if let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind {
                call.intrinsic = MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom { policy_def, remap, transform });
            }
        }
    }

    /// `@ nucleum` selects compute; all other stages come from caller bindings.
    /// Conflicting device roles are diagnosed when neither route selects a stage.
    fn compute_shader_stage(
        &mut self,
        function: &HirFunction,
        def_id: DefId,
        _span: Span,
    ) -> Option<MirKernelShaderStage> {
        let stage = shader_stage_for_function(function).or_else(|| self.options.stage_bindings.get(&def_id).copied());
        stage
    }

    /// Require a return type before lowering a source callable; missing types abort this function,
    /// not the walk.
    fn lower_function(&mut self, item: &HirItem, function: &HirFunction, body_ctx: &BodyLoweringContext<'_, '_>) {
        if function.field_walk_template {
            return;
        }
        let Some(return_ty) = function.ret_ty else {
            self.errors
                .push(MirError::missing_type(item.span, "function return type"));
            return;
        };
        self.push_lowered_callable(
            function.name,
            item.def_id,
            item.span,
            return_ty,
            function,
            &item.annotations,
            CallableLoweringTarget::Function(function),
            body_ctx,
        );
    }

    /// Find the pre-interned generic self application; `None` for nongeneric structs or missing
    /// carriers.
    fn applied_genus_receiver(&self, def_id: DefId, strukt: &HirStruct) -> Option<TypeId> {
        use radix_types::AppliedArg;

        if strukt.type_params.is_empty() {
            return None;
        }

        #[expect(clippy::cast_possible_truncation, reason = "TypeId is u32 by design")]
        (0..self.types.type_count()).find_map(|index| {
            let id = TypeId(index as u32);
            let Type::Applied(base, args) = self.types.get(id) else {
                return None;
            };
            if !matches!(self.types.get(*base), Type::Struct(found) if *found == def_id)
                || args.len() != strukt.type_params.len()
            {
                return None;
            }
            args.iter()
                .zip(&strukt.type_params)
                .all(|(arg, param)| match arg {
                    AppliedArg::Type(ty) => {
                        param.is_typus() && matches!(self.types.get(*ty), Type::Param(name) if *name == param.name)
                    }
                    AppliedArg::Size(index) => {
                        param.kind == radix_syntax::GenericParamKind::Size
                            && matches!(self.types.get_index(*index), IndexExpr::Param(name) if *name == param.name)
                    }
                    AppliedArg::Policy(policy) => {
                        param.kind == radix_syntax::GenericParamKind::Policy
                            && matches!(policy, radix_types::GenericPolicyArg::Param(name) if *name == param.name)
                    }
                })
                .then_some(id)
        })
    }

    /// Lower a genus method as an ordinary MIR function with an explicit receiver parameter bound
    /// to the struct definition used by `ego`.
    fn lower_method(
        &mut self,
        struct_item: &HirItem,
        strukt: &HirStruct,
        method: &HirMethod,
        body_ctx: &BodyLoweringContext<'_, '_>,
    ) {
        let Some(return_ty) = method.func.ret_ty else {
            self.errors
                .push(MirError::missing_type(method.span, "method return type"));
            return;
        };
        let receiver_ty = self
            .applied_genus_receiver(struct_item.def_id, strukt)
            .or_else(|| self.types.find_struct(struct_item.def_id));
        let Some(receiver_ty) = receiver_ty else {
            self.errors
                .push(MirError::missing_type(method.span, "method receiver type"));
            return;
        };
        self.push_lowered_callable(
            method.func.name,
            method.def_id,
            method.span,
            return_ty,
            &method.func,
            &method.annotations,
            CallableLoweringTarget::Method { struct_item, strukt, method, receiver_ty },
            body_ctx,
        );
    }

    /// Append the callable and its synthetics, carrying storage/closure/device facts out of the
    /// builder. Body errors precede stage diagnostics; the outer pipeline rejects errors before
    /// validation.
    fn push_lowered_callable(
        &mut self,
        name: Symbol,
        def_id: DefId,
        span: Span,
        return_ty: TypeId,
        function: &HirFunction,
        annotations: &[radix_hir::HirAnnotation],
        target: CallableLoweringTarget<'_>,
        body_ctx: &BodyLoweringContext<'_, '_>,
    ) {
        let error_ty = function.err_ty.map(MirType::semantic);
        // Slots and signatures carry the payload of an access-marked return, the same storage law
        // parameters and locals already follow; callers unwrap at their destination temps.
        let return_storage = return_storage_ty(self.types, return_ty);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; lowered function count is bounded by u32::MAX"
        )]
        let parent_function_id = MirFunctionId(self.functions.len() as u32);
        let device_role = if self.options.air_lanes_as_host
            && self.unit.radix_lanes.lane_for(def_id) == Some(radix_semantic_core::RadixLane::Air)
        {
            None
        } else {
            device_role_for_function(function)
        };
        let shader_stage = if self.options.kernel_lowering == KernelLowering::Host && function.is_kernel {
            None
        } else {
            self.compute_shader_stage(function, def_id, span)
        };
        // The host launches a public infallible kernel as a grid; every other lowering runs inside
        // a caller's invocation.
        let lane_role = if is_public_entry(annotations, self.interner) && error_ty.is_none() {
            lane_form::LaneFormRole::Launch
        } else {
            lane_form::LaneFormRole::Call
        };
        let prelaunch_plan = (device_role == Some(MirDeviceRole::Kernel)
            && self.options.kernel_lowering == KernelLowering::Device
            && shader_stage.is_some())
        .then(|| self.extract_kernel_prelaunch_plan(&target))
        .flatten();
        let CallableLoweringParts {
            params,
            locals,
            temps,
            blocks,
            errors,
            synthetics,
            closure_environments,
            device_function_metadata,
            lane_domain_local,
            lane_domain_field,
            lane_region_mode,
            group_outer_axes,
            hidden_size_start,
            returned_grid_reduction,
            carried_seeds,
            carried_ranges,
            proven_int_ranges,
        } = if let Some(replacement) = self.options.air_forward_bodies.get(&def_id) {
            CallableLoweringParts {
                params: replacement.params.clone(),
                locals: replacement.locals.clone(),
                temps: replacement.temps.clone(),
                blocks: replacement.blocks.clone(),
                errors: Vec::new(),
                synthetics: Vec::new(),
                closure_environments: Vec::new(),
                device_function_metadata: Default::default(),
                lane_domain_local: None,
                lane_domain_field: None,
                lane_region_mode: radix_mir::device::MirThreadRegionMode::Lane,
                group_outer_axes: None,
                hidden_size_start: None,
                returned_grid_reduction: false,
                carried_seeds: Default::default(),
                carried_ranges: Vec::new(),
                proven_int_ranges: Default::default(),
            }
        } else {
            self.lower_callable_body(
                body_ctx,
                &CallableLoweringConfig {
                    error_ty,
                    declared_return_ty: return_storage,
                    parent_function_id,
                    device_role,
                    lane_role,
                    target,
                    def_id,
                    kernel_slice_aliases_admitted: function.is_kernel,
                },
            )
        };
        // A launched body whose grid result is a whole-grid reduction needs a second, sequential
        // lowering for any device caller, because the grid does not compose into another kernel's
        // lane. Record the pair for `lower_kernel_call_bodies`.
        if returned_grid_reduction && device_role == Some(MirDeviceRole::Kernel) {
            self.grid_reduction_launch_bodies
                .push((parent_function_id, def_id));
        }
        self.errors.extend(errors);
        self.closure_environments.extend(closure_environments);
        self.device_function_metadata
            .extend(device_function_metadata);

        self.carried_ranges.extend(carried_ranges);
        if !proven_int_ranges.temps.is_empty() || !proven_int_ranges.locals.is_empty() {
            self.proven_int_ranges
                .insert(parent_function_id, proven_int_ranges);
        }
        self.carried_seeds
            .entry(def_id)
            .or_default()
            .insert(parent_function_id, carried_seeds);
        self.push_function_with_synthetics(
            MirFunction {
                id: parent_function_id,
                source: Some(def_id),
                name: Some(name),
                params,
                locals,
                temps,
                blocks,
                return_ty: MirType::semantic(return_storage),
                error_ty,
                is_async: function.is_async,
                is_generator: function.is_generator,
                is_arena: function.is_arena,
                shader_stage,
                span,
            },
            synthetics,
        );
        let prelaunch = prelaunch_plan
            .map(|plan| self.lower_kernel_prelaunch_function(def_id, span, error_ty, &target, body_ctx, plan));
        // Device consumers require explicit role/stage/visibility rows; record source visibility
        // now so package consumers need not recover HIR.
        if let (Some(role), Some(shader_stage)) = (device_role, shader_stage) {
            self.device_function_metadata.insert(
                parent_function_id,
                MirDeviceFunctionMetadata {
                    identity: MirSyntheticFunctionIdentity { parent: parent_function_id, ordinal: 0 },
                    role,
                    shader_stage,
                    visibility: if is_public_entry(annotations, self.interner) {
                        MirFunctionVisibility::Public
                    } else {
                        MirFunctionVisibility::Private
                    },
                    origin: MirFunctionOrigin::Source,
                    lane_domain_local,
                    lane_domain_field,
                    lane_region_mode,
                    group_outer_axes,
                    prelaunch,
                    refused_backends: radix_mir::device::MirRefusedBackends::default(),
                    width_refusal: None,
                    // The declared tier of the source kernel. The safe switch already lowered it in
                    // analysis, so this is the effective tier the emitters read.
                    tier: radix_hir::kernel_tier_of(annotations, self.interner),
                    symbol_suffix: radix_hir::kernel_symbol_suffix_of(annotations, self.interner),
                    hidden_size_start,
                },
            );
        }
    }

    /// Collect the contiguous prefix of launch-uniform `assert` and `require ... throw` checks
    /// at the top of a kernel body (including any immutable launch-uniform `Local` bindings they
    /// depend on) for a host prelaunch companion function. The checks also stay in the device
    /// body: a device caller may inline this body into its own lane, and only the companion is
    /// reachable from a dispatch edge.
    fn extract_kernel_prelaunch_plan(&self, target: &CallableLoweringTarget<'_>) -> Option<PrelaunchPrefixPlan> {
        let callable = target.hir_function();
        let body = callable.body.as_ref()?;
        let mut uniform_defs: FxHashSet<DefId> = callable
            .type_params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
            .map(|param| param.def_id)
            .collect();
        for item in &self.unit.hir.items {
            if matches!(item.kind, HirItemKind::Constant(_)) {
                uniform_defs.insert(item.def_id);
            }
        }
        for param in &callable.params {
            if is_prelaunch_scalar_param_ty(self.types, param.ty) {
                uniform_defs.insert(param.def_id);
            }
        }

        let mut statements = Vec::new();
        let mut has_throw = false;
        let mut last_check_len = 0usize;

        for stmt in &body.statements {
            match &stmt.kind {
                HirStatementKind::Local(local)
                    if !local.mutable
                        && local
                            .ty
                            .is_none_or(|ty| is_prelaunch_scalar_param_ty(self.types, ty))
                        && local
                            .init
                            .as_ref()
                            .is_some_and(|init| self.is_prelaunch_uniform_expr(init, &uniform_defs)) =>
                {
                    uniform_defs.insert(local.def_id);
                    statements.push(stmt.clone());
                }
                HirStatementKind::Expr(expr) => match &expr.kind {
                    HirExpressionKind::Assert(cond, message)
                        if self.is_prelaunch_uniform_expr(cond, &uniform_defs)
                            && message
                                .as_deref()
                                .is_none_or(|msg| self.is_prelaunch_uniform_expr(msg, &uniform_defs)) =>
                    {
                        statements.push(stmt.clone());
                        last_check_len = statements.len();
                    }
                    HirExpressionKind::If { cond, then_block, then_catch: None, else_block: None }
                        if self.is_prelaunch_uniform_expr(cond, &uniform_defs)
                            && then_block.expr.is_none()
                            && matches!(
                                then_block.statements.as_slice(),
                                [only]
                                    if matches!(
                                        &only.kind,
                                        HirStatementKind::Expr(inner)
                                            if match &inner.kind {
                                                HirExpressionKind::Throw(err) => {
                                                    self.is_prelaunch_uniform_expr(err, &uniform_defs)
                                                }
                                                HirExpressionKind::Panic(msg) => {
                                                    self.is_prelaunch_uniform_expr(msg, &uniform_defs)
                                                }
                                                _ => false,
                                            }
                                    )
                            ) =>
                    {
                        if let [only] = then_block.statements.as_slice()
                            && let HirStatementKind::Expr(inner) = &only.kind
                            && matches!(inner.kind, HirExpressionKind::Throw(_))
                        {
                            has_throw = true;
                        }
                        statements.push(stmt.clone());
                        last_check_len = statements.len();
                    }
                    _ => break,
                },
                _ => break,
            }
        }

        if last_check_len == 0 {
            return None;
        }
        statements.truncate(last_check_len);
        Some(PrelaunchPrefixPlan { statements, has_throw, span: body.span })
    }

    fn is_prelaunch_uniform_expr(&self, expr: &HirExpression, uniform_defs: &FxHashSet<DefId>) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(_) | HirExpressionKind::Empty => true,
            HirExpressionKind::Path(def_id) => uniform_defs.contains(def_id),
            HirExpressionKind::Field(object, _) => {
                matches!(&object.kind, HirExpressionKind::Path(def_id)
                    if self.unit.resolver.get_symbol(*def_id).is_some_and(|sym| sym.kind == radix_semantic_core::SymbolKind::Module))
                    && expr
                        .ty
                        .is_none_or(|ty| is_prelaunch_scalar_param_ty(self.types, ty))
            }
            HirExpressionKind::Unary(_, inner) | HirExpressionKind::Marked { expr: inner, .. } => {
                self.is_prelaunch_uniform_expr(inner, uniform_defs)
            }
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.is_prelaunch_uniform_expr(lhs, uniform_defs) && self.is_prelaunch_uniform_expr(rhs, uniform_defs)
            }
            HirExpressionKind::Range { start, end, step, .. } => {
                self.is_prelaunch_uniform_expr(start, uniform_defs)
                    && self.is_prelaunch_uniform_expr(end, uniform_defs)
                    && step
                        .as_deref()
                        .is_none_or(|s| self.is_prelaunch_uniform_expr(s, uniform_defs))
            }
            HirExpressionKind::Conversion { source, recovery: None, params, .. } if params.is_empty() => {
                self.is_prelaunch_uniform_expr(source, uniform_defs)
            }
            HirExpressionKind::Widen { operand, .. } => self.is_prelaunch_uniform_expr(operand, uniform_defs),
            HirExpressionKind::FormatCall(_, args) => args
                .iter()
                .all(|arg| self.is_prelaunch_uniform_expr(arg, uniform_defs)),
            HirExpressionKind::Format { value, .. } => self.is_prelaunch_uniform_expr(value, uniform_defs),
            HirExpressionKind::Tuple(items, _) => items
                .iter()
                .all(|item| self.is_prelaunch_uniform_expr(item, uniform_defs)),
            HirExpressionKind::Struct(_, fields) => fields
                .iter()
                .all(|(_, value)| self.is_prelaunch_uniform_expr(value, uniform_defs)),
            _ => false,
        }
    }

    fn lower_kernel_prelaunch_function(
        &mut self,
        def_id: DefId,
        span: Span,
        error_ty: Option<MirType>,
        target: &CallableLoweringTarget<'_>,
        body_ctx: &BodyLoweringContext<'_, '_>,
        plan: PrelaunchPrefixPlan,
    ) -> MirFunctionId {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; lowered function count is bounded by u32::MAX"
        )]
        let prelaunch_id = MirFunctionId(self.functions.len() as u32);
        let prelaunch_error_ty = plan.has_throw.then_some(error_ty).flatten();
        let context = self.builder_context(body_ctx);
        let function_shape_relations = context
            .shapes
            .functions
            .get(&def_id)
            .cloned()
            .unwrap_or_default();
        let function_size_bindings = context
            .shapes
            .function_size_bindings
            .get(&def_id)
            .cloned()
            .unwrap_or_default();
        let formal_parameter_offset = u32::from(matches!(target, CallableLoweringTarget::Method { .. }));
        let callable = target.hir_function();
        let vacuum = self.types.primitive(Primitive::Void);
        let mut builder =
            FunctionBuilder::for_function(self.types, prelaunch_error_ty, context, prelaunch_id, None, None);
        builder.signature.declared_return = Some(MirType::semantic(vacuum));
        builder.signature.function_shape_relations = function_shape_relations;
        builder.signature.formal_parameter_offset = formal_parameter_offset;
        let size_type_params = callable_size_type_params(target);
        builder.signature.size_params = size_param_names(&size_type_params);
        builder.signature.numeric_params = numeric_param_names(&callable.type_params);
        for binding in function_size_bindings {
            if let Some(parameter) = size_type_params.get(binding.parameter as usize)
                && parameter.kind == radix_syntax::GenericParamKind::Size
            {
                builder
                    .signature
                    .size_param_sources
                    .insert(parameter.def_id, binding.witness);
            }
        }
        builder.signature.bound_methods = self.bound_method_targets(&callable.type_params);
        let prelaunch_mode = |mode: HirParamMode| match mode {
            HirParamMode::Mut => HirParamMode::Ref,
            other => other,
        };
        match target {
            CallableLoweringTarget::Function(function) => {
                for param in &function.params {
                    builder.add_param(param.def_id, param.name, param.ty, prelaunch_mode(param.mode), param.span);
                }
                builder.add_missing_size_carrier_params(
                    &function.type_params.iter().collect::<Vec<_>>(),
                    function
                        .body
                        .as_ref()
                        .map_or(Span::default(), |body| body.span),
                );
            }
            CallableLoweringTarget::Method { struct_item, strukt, method, receiver_ty } => {
                builder.add_param(struct_item.def_id, strukt.name, *receiver_ty, HirParamMode::Owned, method.span);
                for param in &method.func.params {
                    builder.add_param(param.def_id, param.name, param.ty, prelaunch_mode(param.mode), param.span);
                }
                add_method_size_carrier_params(&mut builder, strukt, method);
            }
        }
        let prelaunch_block = HirBlock {
            discipline: Default::default(),
            statements: plan.statements,
            expr: None,
            span: plan.span,
            breakable: None,
            end: None,
        };
        builder.closures.shared_bindings = radix_hir::capture::CaptureFacts::for_block(&prelaunch_block).shared;
        let entry = builder.fresh_block(prelaunch_block.span);
        builder.switch_to(entry);
        builder.emit_copy_param_entries();
        builder.materialize_referenced_top_level_consts(&prelaunch_block);
        builder.visit_block(&prelaunch_block);
        builder.terminate_open_current(MirTerminatorKind::Return(None), prelaunch_block.span);
        let blocks = builder.finish_blocks();
        builder.discard_completed_witness_call_frames_from(0);
        let synthetics = builder.take_synthetic_functions();
        self.closure_environments
            .extend(builder.take_closure_environments());
        self.device_function_metadata
            .extend(builder.take_device_function_metadata());
        self.errors.extend(builder.errors);
        self.carried_ranges
            .append(&mut builder.scopes.carried_ranges);
        let prelaunch_ranges = builder.aux.proven_int_ranges.take();
        if !prelaunch_ranges.temps.is_empty() || !prelaunch_ranges.locals.is_empty() {
            self.proven_int_ranges
                .insert(prelaunch_id, prelaunch_ranges);
        }
        self.push_function_with_synthetics(
            MirFunction {
                id: prelaunch_id,
                source: None,
                name: None,
                params: builder.storage.params,
                locals: builder.storage.locals,
                temps: builder.temps,
                blocks,
                return_ty: MirType::semantic(vacuum),
                error_ty: prelaunch_error_ty,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            },
            synthetics,
        );
        prelaunch_id
    }

    /// Assemble a body context by cloning shared module-level `Arc` handles and options.
    fn builder_context(&self, body_ctx: &BodyLoweringContext<'_, 'a>) -> FunctionBuilderContext<'a> {
        let cli = CliLoweringContext {
            parsed_record_fields_by_type: Arc::clone(&self.options.cli_parsed_record_fields_by_type),
            record_fields_by_type: Arc::clone(&self.options.cli_record_fields_by_type),
            adapter_mode: CliAdapterMode::from_active(self.options.cli_adapter_active),
            native_record: self.options.native_cli_record,
            native_records: Arc::clone(&self.options.native_cli_records),
            current_native_record: None,
        };
        let tensor_edges = TensorEdgeLoweringContext {
            policies: Arc::clone(&body_ctx.tensor_edge_policies),
            pending_limes: Arc::clone(&self.pending_tensor_limes),
            pending_sort_directions: Arc::clone(&self.pending_sort_directions),
            pending_tensor_policies: Arc::clone(&self.pending_tensor_policies),
        };
        body_ctx.context_maps.builder_context(
            self.interner,
            body_ctx.empty_textus,
            body_ctx.diagnostics,
            Arc::clone(&body_ctx.body_tables),
            Arc::clone(&body_ctx.shapes),
            tensor_edges,
            cli,
            self.options.kernel_lowering,
        )
    }

    /// Bind parameters before visiting the body: methods prepend a receiver; functions may add CLI
    /// or inherited lanes. A missing body yields no blocks; synthetics and errors are extracted
    /// too.
    fn lower_callable_body(
        &mut self,
        body_ctx: &BodyLoweringContext<'_, '_>,
        config: &CallableLoweringConfig<'_>,
    ) -> CallableLoweringParts {
        let mut context = self.builder_context(body_ctx);
        context.cli.current_native_record = context
            .cli
            .native_records
            .get(&config.target.hir_function().name)
            .copied();
        let function_shape_relations = context
            .shapes
            .functions
            .get(&config.def_id)
            .cloned()
            .unwrap_or_default();
        let function_size_bindings = context
            .shapes
            .function_size_bindings
            .get(&config.def_id)
            .cloned()
            .unwrap_or_default();
        let formal_parameter_offset = u32::from(matches!(&config.target, CallableLoweringTarget::Method { .. }));
        let callable = config.target.hir_function();
        let shader_stage =
            shader_stage_for_function(callable).or_else(|| self.options.stage_bindings.get(&config.def_id).copied());
        let mut builder = FunctionBuilder::for_function(
            self.types,
            config.error_ty,
            context,
            config.parent_function_id,
            config.device_role,
            shader_stage,
        );
        builder.carried_hir_ids = Arc::clone(&body_ctx.carried_hir_ids);
        builder.device.air_coordinates =
            self.unit.radix_lanes.lane_for(config.def_id) == Some(radix_semantic_core::RadixLane::Air);
        builder.signature.declared_return = Some(MirType::semantic(config.declared_return_ty));
        builder.device.kernel_slice_aliases_admitted = config.kernel_slice_aliases_admitted;
        builder.signature.function_shape_relations = function_shape_relations;
        builder.signature.formal_parameter_offset = formal_parameter_offset;
        let size_type_params = callable_size_type_params(&config.target);
        builder.signature.size_params = size_param_names(&size_type_params);
        builder.signature.numeric_params = numeric_param_names(&callable.type_params);
        for binding in function_size_bindings {
            if let Some(parameter) = size_type_params.get(binding.parameter as usize)
                && parameter.kind == radix_syntax::GenericParamKind::Size
            {
                builder
                    .signature
                    .size_param_sources
                    .insert(parameter.def_id, binding.witness);
            }
        }
        builder.signature.bound_methods = self.bound_method_targets(&callable.type_params);
        let mut lane_form_failed = false;
        let (body, cli_args) = match &config.target {
            CallableLoweringTarget::Function(function) => {
                for param in &function.params {
                    builder.add_param(param.def_id, param.name, param.ty, param.mode, param.span);
                }
                builder.add_missing_size_carrier_params(
                    &function.type_params.iter().collect::<Vec<_>>(),
                    function
                        .body
                        .as_ref()
                        .map_or(Span::default(), |body| body.span),
                );
                if let Some(body) = function.body.as_ref() {
                    let errors_before = builder.errors.len();
                    builder.prepare_lane_region(body, config.lane_role);
                    lane_form_failed = builder.errors.len() > errors_before;
                }
                (function.body.as_ref(), function.cli_args.as_ref())
            }
            CallableLoweringTarget::Method { struct_item, strukt, method, receiver_ty } => {
                builder.add_param(struct_item.def_id, strukt.name, *receiver_ty, HirParamMode::Owned, method.span);
                for param in &method.func.params {
                    builder.add_param(param.def_id, param.name, param.ty, param.mode, param.span);
                }
                add_method_size_carrier_params(&mut builder, strukt, method);
                if let Some(body) = method.func.body.as_ref() {
                    let errors_before = builder.errors.len();
                    builder.prepare_lane_region(body, lane_form::LaneFormRole::Call);
                    lane_form_failed = builder.errors.len() > errors_before;
                }
                (method.func.body.as_ref(), None)
            }
        };

        // A rejected lane form is already the actionable body error. Do not lower its unusable
        // region into MIR and append secondary missing-carrier diagnostics.
        let blocks = match body {
            Some(_) if lane_form_failed => Vec::new(),
            Some(body) => {
                builder.allowed_stored_async = async_surface::linear_stored_async(
                    body,
                    &builder.context.body_tables.function_params,
                    builder.types,
                );
                builder.lower_body_with_cli_args(body, cli_args)
            }
            None => Vec::new(),
        };
        builder.discard_completed_witness_call_frames_from(0);
        let synthetics = builder.take_synthetic_functions();
        let closure_environments = builder.take_closure_environments();
        let device_function_metadata = builder.take_device_function_metadata();
        let lane_domain_local = builder.device.lane.and_then(|region| region.source_local);
        let lane_domain_field = builder.device.lane.and_then(|region| region.source_field);
        let lane_region_mode = thread_region_mode(builder.device.lane);
        let group_outer_axes = group_outer_axes(builder.device.lane);
        let hidden_size_start = builder.signature.hidden_size_start;
        let returned_grid_reduction = builder
            .device
            .lane
            .is_some_and(|region| region.returned_grid_reduction);
        CallableLoweringParts {
            params: builder.storage.params,
            locals: builder.storage.locals,
            temps: builder.temps,
            blocks,
            errors: builder.errors,
            synthetics,
            closure_environments,
            device_function_metadata,
            lane_domain_local,
            lane_domain_field,
            lane_region_mode,
            group_outer_axes,
            hidden_size_start,
            returned_grid_reduction,
            carried_seeds: builder.carried_seeds,
            carried_ranges: builder.scopes.carried_ranges,
            proven_int_ranges: builder.aux.proven_int_ranges.take(),
        }
    }

    /// Keep the parent before its generated functions so the reserved parent ID retains its
    /// position.
    fn push_function_with_synthetics(&mut self, function: MirFunction, synthetics: Vec<MirFunction>) {
        self.functions.push(function);
        self.functions.extend(synthetics);
    }

    /// Build a source-less entry after items, materializing top-level constants before entry
    /// statements. A `numerus` tail becomes the entry return value; other entries return vacuum.
    /// Async/generator flags are false here; this wrapper does not propagate HIR async-entry
    /// posture.
    fn lower_entry(&mut self, entry: &HirBlock, body_ctx: &BodyLoweringContext<'_, '_>) {
        let vacuum = self.types.primitive(Primitive::Void);
        let numerus = self.types.primitive(Primitive::Int);
        let mut entry_return_ty = MirType::semantic(vacuum);
        let context = self.builder_context(body_ctx);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; lowered function count is bounded by u32::MAX"
        )]
        let parent_function_id = MirFunctionId(self.functions.len() as u32);
        let (locals, temps, blocks, errors, synthetics, closure_environments, device_function_metadata) = {
            let mut builder = FunctionBuilder::for_function(self.types, None, context, parent_function_id, None, None);
            builder.allowed_stored_async =
                async_surface::linear_stored_async(entry, &builder.context.body_tables.function_params, builder.types);
            let captures = radix_hir::capture::CaptureFacts::for_block(entry);
            builder.lazy_cursor_bindings = control::lazy_cursor_bindings(entry, &captures.captured);
            builder.closures.shared_bindings = captures.shared;
            let entry_block = builder.fresh_block(entry.span);
            builder.switch_to(entry_block);
            let mut consts_lowered = true;
            for item in &self.unit.hir.items {
                if let HirItemKind::Constant(const_item) = &item.kind
                    && builder
                        .lower_const_binding(item.def_id, const_item, item.span)
                        .is_none()
                {
                    consts_lowered = false;
                    break;
                }
            }
            if consts_lowered {
                builder.lower_raw_entry_args(entry, self.unit.hir.entry_args_name);
                if let Some(expr) = entry.expr.as_deref() {
                    match builder.lower_block_expr(entry, expr) {
                        Some(operand) => {
                            entry_return_ty = MirType::semantic(numerus);
                            if builder.current_is_open()
                                && let Some(source_ty) = builder.expr_ty(expr)
                            {
                                // Compare in the exact expression carrier before narrowing: a wide
                                // value must not wrap into the valid process-status range. The
                                // invalid sentinel is checked by the ordinary entry-status path.
                                let operand = if source_ty.semantic_id() == numerus {
                                    operand
                                } else {
                                    let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
                                    let nonnegative = builder.binary_temp(
                                        MirBinOp::GtEq,
                                        operand.clone(),
                                        MirOperand::Constant(MirConstant::Int(0)),
                                        boolean,
                                        expr.span,
                                    );
                                    let within = builder.binary_temp(
                                        MirBinOp::LtEq,
                                        operand.clone(),
                                        MirOperand::Constant(MirConstant::Int(255)),
                                        boolean,
                                        expr.span,
                                    );
                                    let valid =
                                        builder.binary_temp(MirBinOp::And, nonnegative, within, boolean, expr.span);
                                    let good = builder.fresh_block(expr.span);
                                    let bad = builder.fresh_block(expr.span);
                                    builder.terminate_current(
                                        MirTerminatorKind::Branch {
                                            condition: valid,
                                            then_block: good,
                                            else_block: bad,
                                        },
                                        expr.span,
                                    );
                                    builder.switch_to(bad);
                                    builder.terminate_current(
                                        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(256)))),
                                        expr.span,
                                    );
                                    builder.switch_to(good);
                                    builder.convert_operand_to(operand, source_ty, numerus, expr.span)
                                };
                                builder.terminate_open_current(MirTerminatorKind::Return(Some(operand)), entry.span);
                            }
                        }
                        None => {
                            builder.terminate_open_current(MirTerminatorKind::Return(None), entry.span);
                        }
                    }
                } else {
                    builder.visit_block(entry);
                    builder.terminate_open_current(MirTerminatorKind::Return(None), entry.span);
                }
            }
            self.carried_ranges
                .append(&mut builder.scopes.carried_ranges);
            let entry_ranges = builder.aux.proven_int_ranges.take();
            if !entry_ranges.temps.is_empty() || !entry_ranges.locals.is_empty() {
                self.proven_int_ranges
                    .insert(parent_function_id, entry_ranges);
            }
            let blocks = builder.finish_blocks();
            let synthetics = builder.take_synthetic_functions();
            let closure_environments = builder.take_closure_environments();
            let device_function_metadata = builder.take_device_function_metadata();
            (
                builder.storage.locals,
                builder.temps,
                blocks,
                builder.errors,
                synthetics,
                closure_environments,
                device_function_metadata,
            )
        };
        self.errors.extend(errors);
        self.closure_environments.extend(closure_environments);
        self.device_function_metadata
            .extend(device_function_metadata);

        self.push_function_with_synthetics(
            MirFunction {
                id: parent_function_id,
                source: None,
                name: None,
                params: Vec::new(),
                locals,
                temps,
                blocks,
                return_ty: entry_return_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: entry.span,
            },
            synthetics,
        );
    }
}

/// Map the built-in kernel flag to the internal device role.
fn device_role_for_function(function: &HirFunction) -> Option<MirDeviceRole> {
    function.is_kernel.then_some(MirDeviceRole::Kernel)
}

/// Translate the built-in kernel flag to the compute stage.
///
/// Graphics stages are assigned only through explicit caller stage bindings.
pub fn shader_stage_for_function(function: &HirFunction) -> Option<MirKernelShaderStage> {
    function.is_kernel.then_some(MirKernelShaderStage::Compute)
}

impl MirLowerer<'_> {
    /// `(type parameter, method) → contract method` for one callable's `implet` bounds. The first
    /// bound that declares a method wins, matching the typechecker's lookup order.
    fn bound_method_targets(&self, params: &[HirTypeParam]) -> FxHashMap<(Symbol, Symbol), DefId> {
        let mut targets = FxHashMap::default();
        for param in params {
            let radix_hir::HirTypeParamConstraint::Implements(bounds) = &param.constraint else {
                continue;
            };
            for bound in bounds {
                // An ordering bound targets the contract, possibly imported; instantiation selects
                // the concrete or built-in comparison witness.
                if self.unit.types.ordering_contract == Some(bound.contract)
                    && let Some(compare) = self
                        .unit
                        .interner
                        .lookup(radix_semantic_core::radix_contract::ORDERING_METHOD)
                {
                    targets
                        .entry((param.name, compare))
                        .or_insert(bound.contract);
                    continue;
                }
                let Some(interface) = self
                    .unit
                    .hir
                    .items
                    .iter()
                    .find_map(|item| match &item.kind {
                        HirItemKind::Interface(interface) if item.def_id == bound.contract => Some(interface),
                        _ => None,
                    })
                else {
                    continue;
                };
                for method in &interface.methods {
                    targets
                        .entry((param.name, method.name))
                        .or_insert(method.def_id);
                }
            }
        }
        targets
    }
}

/// Generic descriptors in the same order as the checker's function-size bindings.
fn callable_size_type_params<'a>(target: &'a CallableLoweringTarget<'_>) -> Vec<&'a HirTypeParam> {
    let callable = target.hir_function();
    let mut params: Vec<_> = callable.type_params.iter().collect();
    if let CallableLoweringTarget::Method { strukt, .. } = target {
        params.extend(strukt.type_params.iter().filter(|owner| {
            !callable
                .type_params
                .iter()
                .any(|param| param.name == owner.name)
        }));
    }
    params
}

/// Body-visible `magnitudo` parameters, def → name. Value positions carry their compile-time sizes
/// into MIR; `typus` parameters are never values.
fn size_param_names(params: &[&HirTypeParam]) -> FxHashMap<DefId, Symbol> {
    params
        .iter()
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
        .map(|param| (param.def_id, param.name))
        .collect()
}

/// Numeric-constrained generic parameters (`float F`, `signed I`, `unsigned U`, `bits B`) are
/// always scalar values, never resource-bearing aggregates.
fn numeric_param_names(params: &[HirTypeParam]) -> FxHashMap<Symbol, radix_syntax::NumericParamKind> {
    params
        .iter()
        .filter_map(|param| match param.constraint {
            radix_hir::HirTypeParamConstraint::Float => Some((param.name, radix_syntax::NumericParamKind::Float)),
            radix_hir::HirTypeParamConstraint::Decimal => Some((param.name, radix_syntax::NumericParamKind::Decimal)),
            radix_hir::HirTypeParamConstraint::Signed => Some((param.name, radix_syntax::NumericParamKind::Signed)),
            radix_hir::HirTypeParamConstraint::Unsigned => Some((param.name, radix_syntax::NumericParamKind::Unsigned)),
            radix_hir::HirTypeParamConstraint::Bits => Some((param.name, radix_syntax::NumericParamKind::Bits)),
            radix_hir::HirTypeParamConstraint::Word => Some((param.name, radix_syntax::NumericParamKind::Word)),
            radix_hir::HirTypeParamConstraint::Page => Some((param.name, radix_syntax::NumericParamKind::Page)),
            _ => None,
        })
        .collect()
}

/// Interned `IndexExpr::Param` node for one size parameter. Signature shapes intern the node
/// whenever the parameter appears in a type, so the ordinary body-visible case resolves; a
/// parameter with no node anywhere has no symbolic carrier and the path fails closed.
fn symbolic_size_index(types: &TypeTable, name: Symbol) -> Option<IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(clippy::cast_possible_truncation, reason = "IndexId is a u32 arena index by design")]
        let id = IndexId(index as u32);
        matches!(types.get_index(id), IndexExpr::Param(found) if *found == name).then_some(id)
    })
}

/// Walk a shape for explicit runtime nodes, using `seen` to avoid revisiting shared/cyclic
/// subgraphs.
fn index_contains_runtime_extent(types: &TypeTable, index: IndexId, seen: &mut FxHashSet<IndexId>) -> bool {
    index_contains_extent(types, index, false, seen)
}

/// Like `index_contains_runtime_extent`, but a symbolic `size` parameter also counts: lowering
/// resolves a witnessed parameter to a run-time tensor axis, so the shape array type must exist
/// before that resolution is known.
fn index_may_contain_runtime_extent(types: &TypeTable, index: IndexId, seen: &mut FxHashSet<IndexId>) -> bool {
    index_contains_extent(types, index, true, seen)
}

/// Shared shape walk: parameters count only when requested; unresolved/inferred leaves do not
/// count.
fn index_contains_extent(
    types: &TypeTable,
    index: IndexId,
    param_is_runtime: bool,
    seen: &mut FxHashSet<IndexId>,
) -> bool {
    if !seen.insert(index) {
        return false;
    }
    match types.get_index(index) {
        IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } => true,
        IndexExpr::Param(_) => param_is_runtime,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_contains_extent(types, *base, param_is_runtime, seen)
        }
        IndexExpr::Divide { numerator, .. } => index_contains_extent(types, *numerator, param_is_runtime, seen),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_contains_extent(types, *lhs, param_is_runtime, seen)
                || index_contains_extent(types, *rhs, param_is_runtime, seen)
        }
        IndexExpr::Tuple(dimensions) => dimensions
            .iter()
            .any(|dimension| index_contains_extent(types, *dimension, param_is_runtime, seen)),
        IndexExpr::Literal(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}

/// A HIR definition's local slot and storage type, valid only inside its owning builder.
///
/// Created by binding/parameter lowering; its fields are intentionally opaque to external callers.
/// A binding names storage, not a computed value, and does not establish definite initialization.
#[derive(Debug, Clone, Copy)]
pub struct LocalBinding {
    local: MirLocalId,
    ty: MirType,
}

/// Mutable block under construction, addressed by its position in `FunctionBuilder::blocks`.
///
/// A missing terminator means unfinished construction; extraction supplies `Unreachable`. Only
/// validation of the completed program establishes well-formedness.
#[derive(Clone)]
pub struct OpenBlock {
    id: MirBlockId,
    /// Ordered effects and assignments; append only while the block is open. Direct mutation
    /// bypasses builder diagnostics and must preserve operand ordering and type invariants.
    pub statements: Vec<MirStatement>,
    /// `None` while open; `Some` seals the block and determines its outgoing control flow. Do not
    /// clear a terminator to reopen a block: emission-frontier state is tracked separately.
    pub terminator: Option<MirTerminator>,
    span: Span,
}

/// Nearest loop/breakable targets and cleanup depth; absent continue target means a non-loop scope.
#[derive(Debug, Clone, Copy)]
struct BreakableContext {
    lane_exit: Option<MirBlockId>,
    perge_target: Option<MirBlockId>,
    /// Exit edge for `rumpe` (and breakable `fac` fall-through).
    rumpe_target: MirBlockId,
    /// Whether any `rumpe` actually targeted this scope's exit edge. Used to decide if the
    /// after-block stays live when the body's straight-line fall-through is dead (e.g. a body whose
    /// only effect is `rumpe`).
    rumpe_used: bool,
    /// `resource_scopes.len()` when this breakable was pushed: a `rumpe` or `perge` through it
    /// leaves every lexical resource scope opened above this depth, so those scopes' locals release
    /// on the exiting edge.
    resource_depth: usize,
    /// Source HIR id of the loop expression that pushed this context, when it came from an
    /// `Itera*` expression. Carried reductions match this to continue their innermost nest loop.
    hir_id: Option<HirId>,
    /// Logical control destination owned by this breakable scope for targeted jumps.
    target_id: Option<radix_hir::ControlTargetId>,
}

/// Active carried-state reduction fold (`reduce <head> with <init> as <carry> { ... }`).
///
/// `ReduceNext` stores into `state_local`, releases scopes down to the innermost nest loop's
/// depth, and jumps to its `perge_target`. `ReduceStop` releases scopes down to entry depth and
/// exits directly to `exit_block`.
#[derive(Debug, Clone)]
struct CarriedReduceContext {
    state_local: MirLocalId,
    /// The state the step received; a stop returns it. Equal to `state_local` in the inline
    /// fold and in a step without a shadow, the incoming parameter in a shadowed step.
    incoming: MirLocalId,
    state_ty: MirType,
    exit_block: MirBlockId,
    /// Blocks of an extracted step that end in `ReduceStop`.
    stop_exits: Vec<MirBlockId>,
    /// The extracted step's mutable `u32` stop-flag parameter; `None` in the inline fold.
    stop_flag: Option<MirLocalId>,
    /// `breakables.len()` before lowering the carried nest.
    entry_breakables_len: usize,
    /// `resource_scopes.len()` before lowering the carried nest.
    entry_resource_depth: usize,
    /// HIR id(s) of the innermost loop expression(s) in the carried nest.
    innermost_loop_ids: Vec<HirId>,
    /// Whether any `ReduceStop` actually jumped to `exit_block`.
    stop_used: bool,
    range: Option<radix_mir::validate::MirCarriedRange>,
    /// Set in an extracted step body: `ReduceNext` and `ReduceStop` return the state slot from
    /// the step instead of jumping through the enclosing fold's loop and exit blocks.
    step: bool,
}

/// Exact temporaries for one reduction bucket; no per-operation store policy applies. A valued
/// `redde` in the term body updates the fold rather than returning from the enclosing function.
#[derive(Clone)]
struct ReductionBucket {
    accumulator: MirTempId,
    score: MirTempId,
    seen: MirTempId,
    coordinates: Vec<MirTempId>,
}

/// Active fold state redirecting term-body returns into accumulator updates rather than function
/// returns.
#[derive(Clone)]
struct ReductionFoldContext {
    ordered: Option<ordered_reduction::HostFoldPlan>,
    op: radix_hir::HirReductionOp,
    term_ty: MirType,
    accumulator_ty: MirType,
    buckets: Vec<ReductionBucket>,
    coordinates: Vec<MirLocalId>,
    coordinate_ty: MirType,
    group: Option<HirExpression>,
    group_dims: Vec<usize>,
    error_tensor: Option<MirOperand>,
    /// Dynamically shaped grouped sum output; updates are scattered into this tensor at runtime.
    dynamic_output: Option<MirOperand>,
    /// The term binder's local: the element a `First` fold stores when its predicate holds. Unused
    /// by every other operator.
    element: Option<MirLocalId>,
}

/// Result slot for a captured device reduction term body.
#[derive(Debug, Clone, Copy)]
struct FilumCapture {
    term_result: MirLocalId,
    ty: MirType,
}

/// An authored permission scope and its enclosing control boundaries.
#[derive(Debug, Clone, Copy)]
struct EligibilityScopeContext {
    breakables_len: usize,
    /// Monotonic lexical capture order when this permission scope opened.
    capture_depth: usize,
}

/// An open handled block that carries device fault-delivery markers.
#[derive(Debug, Clone, Copy)]
struct DeviceBlockContext {
    /// `breakables.len()` when the block opened: a `rumpe`/`perge` leaves the block exactly when
    /// the target breakable was pushed at or before this depth.
    breakables_len: usize,
    omnia: bool,
}

/// Alternate-exit destination and lexical cleanup records for one handled body.
#[derive(Debug, Clone)]
struct HandlerContext {
    error_place: MirPlace,
    error_ty: MirType,
    error_block: MirBlockId,
    /// Resource-bearing locals and temporaries declared inside the handled body so far, in
    /// declaration order. The body's scope stays on the stack when its error edge seals the block,
    /// so the normal scope-exit release never runs on that edge; the catch block releases temps,
    /// then locals, each in reverse allocation order, before it reads the error.
    resource_locals: Vec<MirLocalId>,
    resource_temps: Vec<MirTempId>,
    /// DFS push order of this capture boundary (shared counter with `TrapContext`), so mixed `fac {
    /// capta { … } }` nesting routes each alternate exit to the innermost boundary.
    depth: usize,
}

/// One lexical resource scope: the resource-bearing locals and temporaries declared inside one HIR
/// block, released when the block exits normally. Error and return edges leave the scope on the
/// stack: the active handler releases its own records on the catch edge, and a return drops the
/// complete frame at run time.
#[derive(Debug, Clone, Default)]
struct ResourceScope {
    temps: Vec<MirTempId>,
    locals: Vec<MirLocalId>,
}

/// Active error capture: route alternate exits to a join/destination instead of a handler or
/// function error return.
#[derive(Debug, Clone)]
struct TrapContext {
    /// Destination the captured result is assigned into.
    destination: MirPlace,
    /// Join block both arms converge on.
    join_block: MirBlockId,
    /// Whether any error wrap block already targets `join_block` (keeps the reachability decision
    /// honest when the body itself diverges).
    error_paths: bool,
    /// DFS push order (shared counter with `HandlerContext`).
    depth: usize,
    /// Captured errors enter a tagged `trapped<R, T>` result, except at raw-error boundaries,
    /// which store the payload unwrapped.
    carrier: TrapCarrier,
    /// Lexical resource depth retained by this capture. Error edges release scopes opened inside
    /// the trap before joining, without mutating the builder's normal-path scope stack.
    resource_depth: usize,
}

/// The carrier shape of one active capture boundary.
#[derive(Debug, Clone)]
enum TrapCarrier {
    /// `capta { ... }`: the destination holds the tagged `trapped<R, T>` result, so the success
    /// path wraps into `returned { value }` and every error path wraps into `thrown { error }`.
    Tagged {
        /// The `trapped<R, T>` application — the destination's type.
        ty: MirType,
        returned_variant: DefId,
        thrown_variant: DefId,
    },
    /// `call ⊥ default` and the dying `⇇` call: the destination is the raw error temp; payloads
    /// store unwrapped.
    RawError,
}

/// Imported namespace/provider identity; package call targets override raw provider routes.
#[derive(Debug, Clone)]
struct ProviderImport {
    kind: MirProviderKind,
    module: Vec<Symbol>,
    item: Symbol,
    /// Whether the import binds a package namespace rather than a selected value or target-native import.
    namespace: bool,
    /// Package-resolved file-interface call targets (`verb → synthesized external-definition id`)
    /// when the import resolves to a sibling user-code module under package identity context.
    /// `None` keeps the provider route (raw import spelling).
    file_interface_functions: Option<FxHashMap<Symbol, DefId>>,
}

/// Resolved method definition, kept independent of receiver spelling.
#[derive(Debug, Clone, Copy)]
struct MethodTarget {
    def_id: DefId,
}

/// Imported method provider route and its canonical call name.
#[derive(Debug, Clone)]
struct ImportedMethodProvider {
    provider: ProviderImport,
    canonical_name: Symbol,
}

/// One callee parameter, snapshotted out of `FunctionBuilderContext::function_params` before
/// call lowering mutably borrows the builder.
#[derive(Clone, Copy)]
struct CallableParamLowerMeta<'a> {
    /// Declared parameter type; `None` for a synthetic receiver slot.
    ty: Option<TypeId>,
    optional: bool,
    default: Option<&'a HirExpression>,
}

/// Per-module declaration tables shared by every body context through one `Arc`.
#[derive(Clone, Default)]
pub(in crate::lower) struct BodyDeclarationTables<'a> {
    pub(in crate::lower) structs: FxHashMap<DefId, Vec<&'a HirField>>,
    /// Field-name → `MirType` metadata for EVERY struct the analysis knows (local + imported
    /// file-interface structs). Local structs are also in `structs`; imported structs exist
    /// only here. Aggregate materialization falls back to this map for zero-init of imported
    /// struct-typed values.
    pub(in crate::lower) struct_field_types: FxHashMap<DefId, FxHashMap<radix_lexer::Symbol, MirType>>,
    /// Sponte fields use nullable storage despite their plain declared field type.
    pub(in crate::lower) nullable_struct_fields: FxHashMap<DefId, FxHashSet<Symbol>>,
    pub(in crate::lower) function_params: FxHashMap<DefId, Vec<context::CallableParamMeta<'a>>>,
    pub(in crate::lower) imported_function_params: Arc<FxHashMap<DefId, Vec<ImportedCallableParam>>>,
}

/// Tensor-edge policy lookup and shared pending callback queue for custom `limes` handlers.
#[derive(Clone)]
pub(in crate::lower) struct TensorEdgeLoweringContext {
    pub(in crate::lower) policies: Arc<radix_hir::TensorEdgePolicyTable>,
    pub(in crate::lower) pending_limes: Arc<Mutex<Vec<PendingTensorLimes>>>,
    pub(in crate::lower) pending_sort_directions: Arc<Mutex<Vec<PendingSortDirection>>>,
    pub(in crate::lower) pending_tensor_policies: Arc<Mutex<Vec<PendingTensorPolicy>>>,
}

impl Default for TensorEdgeLoweringContext {
    fn default() -> Self {
        Self {
            policies: Arc::new(radix_hir::TensorEdgePolicyTable::default()),
            pending_limes: Arc::new(Mutex::new(Vec::new())),
            pending_sort_directions: Arc::new(Mutex::new(Vec::new())),
            pending_tensor_policies: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

/// Whether CLI record construction reads temps filled by an active caller adapter or uses
/// descriptor defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::lower) enum CliAdapterMode {
    #[default]
    Inactive,
    Active,
}

impl CliAdapterMode {
    const fn from_active(active: bool) -> Self {
        if active { Self::Active } else { Self::Inactive }
    }

    pub(in crate::lower) const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Descriptor-derived and runtime-parsed CLI record metadata for `argumenta` lowering.
#[derive(Clone, Default)]
pub(in crate::lower) struct CliLoweringContext {
    pub(in crate::lower) parsed_record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    /// Descriptor-derived CLI record fields keyed by `argumenta` record type; the shared
    /// default-path fallback when the caller supplied no parsed runtime fields for a CLI record
    /// local.
    pub(in crate::lower) record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    pub(in crate::lower) adapter_mode: CliAdapterMode,
    pub(in crate::lower) native_record: Option<(TypeId, Symbol, Symbol)>,
    pub(in crate::lower) native_records: Arc<FxHashMap<Symbol, (TypeId, Symbol, Symbol)>>,
    pub(in crate::lower) current_native_record: Option<(TypeId, Symbol, Symbol)>,
}

/// Semantic maps and runtime symbols read by a function builder.
///
/// Production context comes from `LoweringContextMaps` for the same analyzed module. Arc-backed
/// sub-tables avoid repeating collection per body; source references retain the input lifetime.
/// Nested builders also share the mutex-protected pending tensor-policy callback queue.
#[derive(Clone)]
pub struct FunctionBuilderContext<'a> {
    interner: Option<&'a Interner>,
    empty_textus: Symbol,
    diagnostics: DiagnosticSymbols,
    frozen: Arc<context::FrozenDeclarationMaps<'a>>,
    /// Variant definition to payload names in declaration order; an empty list denotes a unit
    /// variant. A missing key is missing metadata, not a unit variant; `variant_payload` diagnoses
    /// that omission. Kept directly on the context to preserve its public test seam.
    pub variant_fields: Arc<FxHashMap<DefId, Vec<radix_lexer::Symbol>>>,
    body_tables: Arc<BodyDeclarationTables<'a>>,
    shapes: Arc<ShapeLoweringFacts>,
    tensor_edges: TensorEdgeLoweringContext,
    cli: CliLoweringContext,
    /// How kernels lower for this lowering call (see [`KernelLowering`]).
    kernel_lowering: KernelLowering,
    /// Shared lazily built lookup index for read-only generic type instantiation against `types`.
    existing_type_index: Arc<std::cell::OnceCell<radix_mir::generic::ExistingTypeIndex>>,
}

impl<'a> FunctionBuilderContext<'a> {
    /// Snapshot optional/default triples before call lowering mutably borrows the builder to
    /// evaluate defaults; borrowed source expressions remain valid for the analysis lifetime.
    fn callable_param_lower_meta(&self, callee: DefId) -> Option<Vec<CallableParamLowerMeta<'a>>> {
        self.body_tables.function_params.get(&callee).map(|params| {
            params
                .iter()
                .map(|param| CallableParamLowerMeta { ty: param.ty, optional: param.optional, default: param.default })
                .collect()
        })
    }

    #[cfg(test)]
    fn frozen_mut(&mut self) -> &mut context::FrozenDeclarationMaps<'a> {
        Arc::make_mut(&mut self.frozen)
    }

    #[cfg(test)]
    fn body_tables_mut(&mut self) -> &mut BodyDeclarationTables<'a> {
        Arc::make_mut(&mut self.body_tables)
    }

    #[cfg(test)]
    fn shapes_mut(&mut self) -> &mut ShapeLoweringFacts {
        Arc::make_mut(&mut self.shapes)
    }

    /// Construct metadata-free context for isolated builder use.
    ///
    /// The interner is absent; every diagnostic symbol is the sentinel `Symbol(0)`, not a verified
    /// string. Maps are empty and kernel policy is device form. Production lowering populates facts
    /// from analyzed input; this constructor alone cannot resolve names or metadata-dependent
    /// forms.
    pub fn empty() -> Self {
        Self {
            interner: None,
            empty_textus: Symbol(0),
            diagnostics: DiagnosticSymbols::empty(),
            frozen: Arc::new(context::FrozenDeclarationMaps::default()),
            variant_fields: Arc::new(FxHashMap::default()),
            body_tables: Arc::new(BodyDeclarationTables::default()),
            shapes: Arc::new(ShapeLoweringFacts::default()),
            tensor_edges: TensorEdgeLoweringContext::default(),
            cli: CliLoweringContext::default(),
            kernel_lowering: KernelLowering::Device,
            existing_type_index: Arc::new(std::cell::OnceCell::new()),
        }
    }
}

/// Collect top-level constant paths before CFG lowering so each cached local receives its
/// assignment in the function entry block.
struct TopLevelConstCollector<'a> {
    top_level_consts: &'a FxHashMap<DefId, &'a HirConst>,
    found: Vec<DefId>,
    seen: FxHashSet<DefId>,
}

impl HirVisitor for TopLevelConstCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = expr.kind
            && self.top_level_consts.contains_key(&def_id)
            && self.seen.insert(def_id)
        {
            self.found.push(def_id);
        }
        walk_expr(self, expr);
    }
}

/// One record tensor element an assignment target reaches through: the receiver and coordinate list
/// it was read with, and the decoded copy the target's field store mutates (see
/// `ControlScopeState::writebacks`).
#[derive(Clone)]
pub(crate) struct ElementWriteback {
    receiver: MirOperand,
    index: MirOperand,
    element: MirPlace,
}

/// A witness-ended argument store deferred until its call site has lowered every argument.
///
/// The ends are written in the callee's generic names, so the conversion cannot read them while
/// the caller is still evaluating the argument that provides the witness. The frame keeps the
/// raw value and target instead; the call's shape check supplies the argument operands.
#[derive(Debug, Clone)]
pub(super) struct PendingWitnessArg {
    /// Argument position in the call's ABI-order operand list, zero-based.
    ordinal: u32,
    /// Source operand before its checked store into the target.
    value: MirOperand,
    /// Witness-ended target whose inclusive ends still name callee generic parameters.
    target: TypeId,
    /// Semantic type of `value` for the emitted conversion.
    source_ty: MirType,
    /// Conversion modifiers carried over from the deferred store.
    params: Vec<Symbol>,
    /// Original argument store site, so the trap names the parameter.
    site: radix_hir::HirStoreSite,
    /// Source span of the deferred argument expression.
    span: Span,
}

/// Identity of one call whose shape check and deferred witness stores lower callee generic
/// size terms in the caller's scope.
///
/// A call relation may retain the callee's rigid generic parameter (`Param(A)`) when the
/// binding is itself the caller's generic parameter (`Param(N)`): neither a run-time witness
/// nor a literal, so neither `call_size_bindings` nor static substitution resolves it alone.
/// While this context is active, shape lowering maps such a term through the call's resolved
/// generic row and lowers every caller-scope size term against formal locals instead of the
/// call's argument ordinals.
#[derive(Debug, Clone, Copy)]
pub(super) struct CallWitnessSubstitution {
    /// Call expression whose shape check is running.
    site: HirId,
    /// Resolved callee when the call named a definition directly.
    callee: Option<DefId>,
    /// Argument ordinals skip an implicit receiver when mapping call terms.
    parameter_offset: u32,
}

/// Mutable storage and control-flow construction for one function.
///
/// Typed HIR and context must agree with `types`. `storage.frontier.current() == None` means no
/// emission frontier; `switch_to` selects an unfinished block. Emission after sealing records an
/// error. Lowering can leave partial storage/CFG on failure: reject `errors` and validate completed
/// MIR before execution. IDs are dense construction-local slots; never remove or reorder
/// storage/blocks. Allocation assumes local/temp/block counts fit `u32` and the value counter does
/// not overflow. Type/index IDs and symbols must be in bounds; arena access can panic on malformed
/// input.
///
/// Authoritative record of the last authored outward exit (`redde`/`iace` transfer, abort,
/// escape edge) sealed on this builder: the high-water fingerprint of every append-only
/// construction surface at the moment the terminator was sealed. A staged reduction frame
/// publishes a silent failure only when its current state still equals this mark, so the
/// exit — not a later silent failure — explains the missing value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lower) struct DivergenceMark {
    temps: usize,
    blocks: usize,
    statements: usize,
    locals: usize,
    pending_limes: usize,
    pending_sort_directions: usize,
    pending_tensor_policies: usize,
}

/// Expression lowering uses `None` both for failure and intentional divergence. A returned operand
/// likewise does not prove the frontier is open. The whole-module coordinator, rather than this
/// construction API, owns final diagnostic rejection and the validation token.
pub struct FunctionBuilder<'a> {
    /// Active lazy caches for eligible point-method callsites in a space reduction.
    space_projection_caches: FxHashMap<HirId, SpaceProjectionCache>,
    // Cached range components and collection sources of synthetic comma heads.
    captured_head_values: FxHashMap<HirId, (MirLocalId, MirType)>,
    lazy_cursor_bindings: FxHashSet<DefId>,
    lazy_cursor_temps: FxHashMap<DefId, (MirTempId, DefId)>,
    carried_hir_ids: Arc<FxHashSet<HirId>>,
    carried_seeds: FxHashSet<MirValueId>,
    awaited_operand: Option<HirId>,
    stored_async: FxHashMap<DefId, HirExpression>,
    stored_async_args: FxHashMap<DefId, FxHashMap<HirId, MirOperand>>,
    active_async_args: FxHashMap<HirId, MirOperand>,
    allowed_stored_async: FxHashSet<DefId>,
    types: &'a TypeTable,
    /// Companion semantic facts and runtime symbols for this body; replacements must describe the
    /// same arenas and definitions. Empty context supports only metadata-independent construction.
    pub context: FunctionBuilderContext<'a>,
    /// Definition-to-local bindings established by declaration/parameter lowering. Entries may
    /// refer to deferred, uninitialized storage and are not a definite-assignment proof.
    pub bindings: FxHashMap<DefId, LocalBinding>,
    /// Function-local temporary declarations; append-only allocation uses vector positions as IDs.
    pub temps: Vec<MirTemp>,
    /// Dense block storage; preserve positions while any block ID is in use.
    pub blocks: Vec<OpenBlock>,
    /// Accumulated construction failures; nonempty disqualifies the body from success. Clearing
    /// this vector does not repair partial MIR or undo a failed operation.
    pub errors: Vec<MirError>,
    storage: FunctionStorage,
    signature: CallableSignatureFacts,
    scopes: ControlScopeState,
    device: DeviceBodyState,
    closures: ClosureLoweringState,
    synthetics: SyntheticBodyOutput,
    aux: LoweringAuxState,
    /// Divergence evidence recorded by `terminate_current` at the last authored outward exit.
    /// A reduction staging transaction clears its staged copy at entry so only exits emitted
    /// while staging count, and publishes only when the frame is still frozen at the mark.
    divergence_mark: Option<DivergenceMark>,
}

impl<'a> FunctionBuilder<'a> {
    /// Create an empty builder with no error exit, device role, stage, or current block.
    ///
    /// Uses `FunctionBuilderContext::empty` and parent ID zero for isolated construction. `types`
    /// must resolve every supplied type. Allocate and select a block before emitting statements;
    /// use `lower_analyzed_unit` for production lowering and validation.
    pub fn new(types: &'a TypeTable) -> Self {
        Self::for_function(types, None, FunctionBuilderContext::empty(), MirFunctionId(0), None, None)
    }

    /// Initialize a fresh body; no CFG block exists until body/entry lowering allocates one.
    fn for_function(
        types: &'a TypeTable,
        error_ty: Option<MirType>,
        context: FunctionBuilderContext<'a>,
        parent_function_id: MirFunctionId,
        device_role: Option<MirDeviceRole>,
        shader_stage: Option<MirKernelShaderStage>,
    ) -> Self {
        Self {
            types,
            context,
            space_projection_caches: FxHashMap::default(),
            captured_head_values: FxHashMap::default(),
            lazy_cursor_bindings: FxHashSet::default(),
            lazy_cursor_temps: FxHashMap::default(),
            bindings: FxHashMap::default(),
            temps: Vec::new(),
            blocks: Vec::new(),
            errors: Vec::new(),
            awaited_operand: None,
            stored_async: FxHashMap::default(),
            stored_async_args: FxHashMap::default(),
            active_async_args: FxHashMap::default(),
            allowed_stored_async: FxHashSet::default(),
            carried_hir_ids: Arc::default(),
            carried_seeds: FxHashSet::default(),
            storage: FunctionStorage::default(),
            signature: CallableSignatureFacts::new(error_ty, parent_function_id),
            scopes: ControlScopeState::default(),
            device: DeviceBodyState::new(device_role, shader_stage),
            closures: ClosureLoweringState::default(),
            synthetics: SyntheticBodyOutput::default(),
            aux: LoweringAuxState::default(),
            divergence_mark: None,
        }
    }

    pub(super) fn existing_type_index(&self) -> &radix_mir::generic::ExistingTypeIndex {
        self.context
            .existing_type_index
            .get_or_init(|| radix_mir::generic::ExistingTypeIndex::build(self.types))
    }

    /// Whether this body lowers in the device-translatable form: it is a device function and the
    /// route does not ask for host kernel lowering.
    fn is_device_lowering(&self) -> bool {
        self.device.role.is_some() && self.context.kernel_lowering == KernelLowering::Device
    }

    /// Whether this body is a kernel entry lowered in device-translatable form.
    ///
    /// The checker admits kernel range slices only in a kernel entry (`current_nucleum_entry`), so
    /// lowering records and composes them only there. A device helper refuses a slice as a value,
    /// matching the checker's refusal outside an entry rather than turning it into an unchecked
    /// alias.
    fn is_device_kernel_entry_lowering(&self) -> bool {
        self.device.kernel_slice_aliases_admitted && self.is_device_lowering()
    }

    /// Whether the route lowers kernels as ordinary host functions. Unlike `is_device_lowering`,
    /// this holds for every body of the lowering call, kernel or not.
    fn is_host_kernel_lowering(&self) -> bool {
        self.context.kernel_lowering == KernelLowering::Host
    }

    /// The run-time witness recorded for a body-visible `size` parameter: the tensor argument axis
    /// that carries its value (`fn decode<size N>( tensor<f32, [N]> proto, ..)` records `proto`'s
    /// first axis). `None` means the parameter has no value at the use site.
    fn size_param_source(&self, symbol: Symbol) -> Option<IndexId> {
        let def_id = self
            .signature
            .size_params
            .iter()
            .find_map(|(def_id, name)| (*name == symbol).then_some(*def_id))?;
        self.signature.size_param_sources.get(&def_id).copied()
    }

    /// Start an argument-lowering frame, discarding completed frames whose call never drained.
    ///
    /// A completed frame is inert for conversions (see [`Self::active_witness_call_frame`]) and
    /// is dropped here so a route without a shape check does not accumulate one per call.
    pub(super) fn begin_witness_call_frame(&mut self) {
        let undrained = self.scopes.witness_calls.begin_frame();
        self.record_undrained_witness_args(undrained);
    }

    /// Drop completed frames at or above `start`, refusing a deferred store no shape check bound.
    ///
    /// A route that lowers arguments but emits no call-boundary shape check cannot bind the
    /// callee's generic end, so the store must refuse by name rather than pass unchecked. A frame
    /// completed above an in-progress frame belongs to such a returned call.
    pub(super) fn discard_completed_witness_call_frames_from(&mut self, start: usize) {
        let undrained = self.scopes.witness_calls.discard_completed_from(start);
        self.record_undrained_witness_args(undrained);
    }

    /// Mark the innermost frame complete without dropping its pending stores.
    ///
    /// Frames completed above it belong to calls whose lowering already returned without a shape
    /// check, so they can never drain and are dropped here.
    pub(super) fn end_witness_call_frame(&mut self) {
        let undrained = self.scopes.witness_calls.end_frame();
        self.record_undrained_witness_args(undrained);
    }

    fn record_undrained_witness_args(&mut self, undrained: Vec<PendingWitnessArg>) {
        for entry in undrained {
            self.errors.push(MirError::not_yet(
                entry.span,
                "runtime witness store argument reached no call shape check",
            ));
        }
    }

    /// The innermost frame still lowering arguments; completed frames awaiting a drain are inert.
    pub(super) fn active_witness_call_frame(&self) -> Option<usize> {
        self.scopes.witness_calls.active_frame_index()
    }

    /// Record the argument position the innermost in-progress frame is lowering.
    pub(super) fn set_witness_call_argument(&mut self, ordinal: u32) {
        self.scopes.witness_calls.set_argument(ordinal);
    }

    /// Whether an argument target has an inclusive end requiring call-site substitution.
    fn witness_store_target_needs_call_witness(&self, target: TypeId) -> bool {
        let Some((_, _, lo, hi)) = self.types.witness_ranged_parts(target) else {
            return false;
        };
        self.index_names_unresolved_size_param(lo) || self.index_names_unresolved_size_param(hi)
    }

    /// Whether `index` reaches a callee size parameter.
    fn index_names_unresolved_size_param(&self, index: IndexId) -> bool {
        match self.types.get_index(index) {
            IndexExpr::Param(_) => true,
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                self.index_names_unresolved_size_param(*base)
            }
            IndexExpr::Divide { numerator, .. } => self.index_names_unresolved_size_param(*numerator),
            _ => false,
        }
    }

    /// Resolve witnessed size parameters only on paths that request runtime witnesses, notably
    /// byte-to-tensor conversion. Other paths preserve symbolic size terms for instantiation.
    fn body_index_contains_runtime_extent(
        &self,
        index: IndexId,
        seen: &mut FxHashSet<IndexId>,
        witnessed_size_params: bool,
    ) -> bool {
        if !seen.insert(index) {
            return false;
        }
        match self.types.get_index(index) {
            IndexExpr::Param(symbol) if witnessed_size_params => self
                .size_param_source(*symbol)
                .is_some_and(|source| self.body_index_contains_runtime_extent(source, seen, witnessed_size_params)),
            IndexExpr::Param(_) | IndexExpr::Literal(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
            IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } => true,
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                self.body_index_contains_runtime_extent(*base, seen, witnessed_size_params)
            }
            IndexExpr::Divide { numerator, .. } => {
                self.body_index_contains_runtime_extent(*numerator, seen, witnessed_size_params)
            }
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                self.body_index_contains_runtime_extent(*lhs, seen, witnessed_size_params)
                    || self.body_index_contains_runtime_extent(*rhs, seen, witnessed_size_params)
            }
            IndexExpr::Tuple(dimensions) => dimensions
                .iter()
                .any(|dimension| self.body_index_contains_runtime_extent(*dimension, seen, witnessed_size_params)),
        }
    }

    /// The innermost active `capta` trap when it is the innermost capture boundary (deeper than any
    /// active `cape` handler), marking that an error wrap block will target the trap join. `None`
    /// keeps the existing handler / propagation routing.
    fn take_innermost_trap(&mut self) -> Option<TrapContext> {
        self.scopes.take_innermost_trap()
    }

    /// Ordinary callable body path without descriptor-backed CLI arguments.
    fn lower_body(&mut self, body: &HirBlock) -> Vec<MirBlock> {
        self.lower_body_with_cli_args(body, None)
    }

    /// Emit entry shape checks, copy-parameter duplicates, CLI records, and referenced constants
    /// before body control flow. Add a fall-through return only if the frontier remains open, then
    /// drain blocks.
    fn lower_body_with_cli_args(&mut self, body: &HirBlock, cli_args: Option<&radix_hir::HirParam>) -> Vec<MirBlock> {
        let captures = radix_hir::capture::CaptureFacts::for_block(body);
        self.lazy_cursor_bindings = control::lazy_cursor_bindings(body, &captures.captured);
        self.closures.shared_bindings = captures.shared;
        let entry = self.fresh_block(body.span);
        self.switch_to(entry);
        // Entry checks precede body effects; their diagnostic state, not a return value, determines
        // whether the enclosing lowering may eventually succeed.
        self.emit_function_entry_shape_check(body.span);
        self.emit_copy_param_entries();
        if let Some(cli_args) = cli_args {
            self.add_runtime_record_local(cli_args);
        }
        self.materialize_referenced_top_level_consts(body);
        self.visit_block(body);
        // A fall-through optional return is none, not a missing value: the ABI still carries the
        // result word, so the return edge must supply the declared type's nil.
        if self.current_is_open()
            && self
                .signature
                .declared_return
                .is_some_and(|ty| self.returns_optional_nil(ty.semantic_id()))
        {
            self.terminate_open_current(
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Nil))),
                body.span,
            );
        } else {
            self.terminate_open_current(MirTerminatorKind::Return(None), body.span);
        }
        self.finish_blocks()
    }

    /// Whether a declared return type carries `nil` and therefore has a natural fall-through
    /// value: an option, a nil-containing union, or one of the dynamic nil carriers.
    fn returns_optional_nil(&self, ty: TypeId) -> bool {
        match self.normalized_type(ty) {
            Type::Option(_)
            | Type::Primitive(Primitive::None | Primitive::Unknown | Primitive::Json | Primitive::Value) => true,
            Type::Union(members) => {
                let nihil = self.types.primitive(Primitive::None);
                members.contains(&nihil)
            }
            _ => false,
        }
    }

    /// Peel aliases only; access markers are handled separately by their callers.
    fn normalized_type(&self, mut ty: TypeId) -> &Type {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                other => return other,
            }
        }
    }

    /// Peel access wrappers before method lookup, as semantic checking does; otherwise marked
    /// receivers cannot resolve.
    fn method_receiver_payload_id(&self, ty: TypeId) -> TypeId {
        self.types.peel_access_marker(ty).1
    }

    /// Find a nominal struct under access markers and an optional generic application; other
    /// receivers return `None`.
    fn method_receiver_struct_def(&self, ty: TypeId) -> Option<DefId> {
        let payload = self.method_receiver_payload_id(ty);
        match self.types.get(payload) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Applied(base, _) => match self.types.get(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct SpaceProjectionCache {
    index: MirLocalId,
    stride: i64,
    end: MirLocalId,
    value: MirLocalId,
    value_ty: MirType,
}

/// Canonicalize decimal big-integer digits to `Int`/`UInt` when they fit, else `Magnus`; parse
/// failure preserves the digits.
pub(super) fn inf_literal_constant(digits: &str) -> MirConstant {
    match handroll::Magnus::parse_decimal(digits) {
        Ok(value) => {
            if let Some(v) = value.to_i64() {
                MirConstant::Int(v)
            } else if let Some(v) = value.to_u64() {
                MirConstant::UInt(v)
            } else {
                MirConstant::Magnus(value.to_string())
            }
        }
        Err(_) => MirConstant::Magnus(digits.to_owned()),
    }
}

/// Scalar operator translation after shaped unary dispatch.
fn mir_un_op(op: HirUnOp) -> MirUnOp {
    match op {
        HirUnOp::Neg => MirUnOp::Neg,
        HirUnOp::Not => MirUnOp::Not,
        HirUnOp::BitNot => MirUnOp::BitNot,
    }
}

/// Primitive fallback only; contextual, lifted, and short-circuit cases must be intercepted by
/// callers.
fn mir_bin_op(op: HirBinOp) -> Option<MirBinOp> {
    match op {
        HirBinOp::Add => Some(MirBinOp::Add),
        HirBinOp::Sub => Some(MirBinOp::Sub),
        HirBinOp::Mul => Some(MirBinOp::Mul),
        HirBinOp::Div => Some(MirBinOp::Div),
        HirBinOp::Mod => Some(MirBinOp::Mod),
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq | HirBinOp::Is => Some(MirBinOp::Eq),
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq | HirBinOp::IsNot => Some(MirBinOp::NotEq),
        HirBinOp::Lt => Some(MirBinOp::Lt),
        HirBinOp::Gt => Some(MirBinOp::Gt),
        HirBinOp::LtEq => Some(MirBinOp::LtEq),
        HirBinOp::GtEq => Some(MirBinOp::GtEq),
        HirBinOp::And => Some(MirBinOp::And),
        HirBinOp::Or => Some(MirBinOp::Or),
        HirBinOp::Coalesce => Some(MirBinOp::Coalesce),
        HirBinOp::BitAnd => Some(MirBinOp::BitAnd),
        HirBinOp::BitOr => Some(MirBinOp::BitOr),
        HirBinOp::BitXor => Some(MirBinOp::BitXor),
        HirBinOp::Shl => Some(MirBinOp::Shl),
        HirBinOp::Shr => Some(MirBinOp::Shr),
        // Fuzzy/membership/glyph operations are handled before primitive fallback; refusing them
        // here prevents accidental scalar approximation. True division also needs its conversion
        // path.
        HirBinOp::FuzzyEq
        | HirBinOp::FuzzyNotEq
        | HirBinOp::InRange
        | HirBinOp::Between
        | HirBinOp::NotInRange
        | HirBinOp::NotBetween
        | HirBinOp::Dot
        | HirBinOp::Cross
        | HirBinOp::TensorProduct
        | HirBinOp::Hadamard
        | HirBinOp::HadamardDiv
        | HirBinOp::TrueDiv => None,
    }
}

/// Diagnostic descriptions, not a support matrix: many variants are handled before this fallback is
/// reached.
fn unsupported_expr_kind_name(kind: &HirExpressionKind) -> &'static str {
    match kind {
        HirExpressionKind::MethodCall(..) => "method calls before receiver-aware MIR lowering",
        HirExpressionKind::Field(_, _) => "field access before aggregate place MIR lowering",
        HirExpressionKind::Index(_, _) => "index access before aggregate place MIR lowering",
        HirExpressionKind::OptionalChain(_, _) => "optional chains before nullable control-flow MIR lowering",
        HirExpressionKind::NonNull(_, _) => "non-null assertions before nullable control-flow MIR lowering",
        HirExpressionKind::Marked { .. } => "value-side markers before marked-value MIR lowering",
        HirExpressionKind::Gradient { .. } => {
            "gradient expressions before tensor-glyphs 2B backward-companion MIR lowering"
        }
        HirExpressionKind::Block(_) => "block expressions before nested-block MIR lowering",
        // Trap lowers through `visit_trap_expr`; kept exhaustive here for any future caller.
        HirExpressionKind::Trap(_) => "capta trap before capture-boundary MIR lowering",
        HirExpressionKind::CallDefault { .. } => "call default before capture-boundary MIR lowering",
        HirExpressionKind::If { .. } => "si before control-flow MIR lowering",
        HirExpressionKind::Match { .. } => "discerne before switch MIR lowering",
        HirExpressionKind::PolicyDispatch { .. } => {
            "unspecialized compile-time policy dispatch reached MIR lowering"
        }
        HirExpressionKind::PolicyTest { .. } => {
            "unspecialized compile-time policy predicate reached MIR lowering"
        }
        HirExpressionKind::For { .. } => "itera before iterator MIR lowering",
        HirExpressionKind::ForLockstep { .. } => {
            "lockstep itera before aligned-walk MIR lowering"
        }
        // Unreachable from the lowering dispatcher (the range product lowers through
        // `visit_itera_range_expr`); kept so this naming match stays exhaustive for any future
        // caller.
        HirExpressionKind::ForRange { .. } => {
            "range-product itera before ordered-walk MIR lowering"
        }
        HirExpressionKind::ForFields { .. } => {
            "field-walk itera before concrete-field MIR lowering"
        }
        HirExpressionKind::MapFields { .. } => {
            "field mapa before concrete-field MIR lowering"
        }
        HirExpressionKind::Reduction { .. } => "reducta_not_lowered",
        HirExpressionKind::CarriedReduction { .. } => "carried_reduction_source_shape_not_lowered",
        HirExpressionKind::CarriedReduce { .. } => "reducta_carry_not_lowered",
        HirExpressionKind::Scan { .. } => "scan_not_lowered",
        HirExpressionKind::Sort { .. } => "sort_expression_not_lowered",
        HirExpressionKind::ShapedCompare(_) => "shaped_compare_not_lowered",
        HirExpressionKind::Range { ..} => "range expressions before range MIR lowering",
        HirExpressionKind::Array(_) => "array literals before aggregate MIR lowering",
        HirExpressionKind::Struct(_, _) => "struct literals before aggregate MIR lowering",
        HirExpressionKind::Tuple(..) => "tuple literals before aggregate MIR lowering",
        HirExpressionKind::FormatCall(_, _) => "scriptum templates before format intrinsic MIR lowering",
        HirExpressionKind::Format { .. } => "¶ format before format intrinsic MIR lowering",
        HirExpressionKind::ReadLine => "lege before input MIR lowering",
        HirExpressionKind::Comptime(_) => "praefixum before compile-time MIR lowering",
        HirExpressionKind::Embed(_) => "insere before the post-typecheck embed fold",
        HirExpressionKind::Widen { .. } => "bounded-to-inf widening before conversion MIR lowering",
        HirExpressionKind::Assert(_, _) => "adfirma before assert intrinsic MIR lowering",
        HirExpressionKind::Panic(_) => "mori fatal flow",
        HirExpressionKind::Throw(_) => "iace error-flow",
        HirExpressionKind::Handled { .. } => "structured cape before local-handler MIR lowering",
        HirExpressionKind::Closure(..) => "closure expression",
        HirExpressionKind::LegacySuspend(_) => "legacy context-dependent cede carrier",
        HirExpressionKind::Ascribe { .. } => "verte before conversion MIR lowering",
        HirExpressionKind::Conversion { .. } => "conversio before runtime conversion MIR lowering",
        HirExpressionKind::ConversionAssign { .. } => {
            "conversio-assign before conversion-directed assignment MIR lowering"
        }
        HirExpressionKind::Route { .. } => "ad expression before stream conversation MIR lowering",
        HirExpressionKind::Ref(_, _) => "references before borrow-aware MIR lowering",
        HirExpressionKind::Deref(_) => "dereferences before borrow-aware MIR lowering",
        HirExpressionKind::Error => "error expressions",
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::Binary(_, _, _)
        | HirExpressionKind::Unary(_, _)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::Assign(_, _)
        // Await/yield expression forms lower through their own dispatch arms (`async_surface.rs`);
        // they are unreachable here.
        | HirExpressionKind::ReturnAwait(_)
        | HirExpressionKind::Await(_)
        | HirExpressionKind::Yield(_)
        // CopyInto and SinkInto lower through their own visitor arms; they are unreachable on the
        // unsupported path.
        | HirExpressionKind::CopyInto { .. }
        | HirExpressionKind::SinkInto { .. }
        | HirExpressionKind::ShapedConversion(_)
        | HirExpressionKind::ShapedConversionAssign(_)
        | HirExpressionKind::TypeCheck { .. }
        | HirExpressionKind::PointConstruct { .. }
        | HirExpressionKind::SpaceSpecialize { .. } => "primitive expression",
    }
}

#[cfg(test)]
#[path = "lower/device_chain_fusion_repeated_operand_test.rs"]
mod device_chain_fusion_repeated_operand_test;

#[cfg(test)]
#[path = "lower/aggregate_test.rs"]
mod aggregate_tests;

#[cfg(test)]
#[path = "lower/not_yet_issue_test.rs"]
mod not_yet_issue_test;

#[cfg(test)]
#[path = "lower/package_instantiate_test.rs"]
mod package_instantiate_test;

#[cfg(test)]
#[path = "lower/ref_param_arg_test.rs"]
mod ref_param_arg_test;

#[cfg(test)]
#[path = "lower/return_shape_test.rs"]
mod return_shape_test;

#[cfg(test)]
#[path = "lower/caught_union_test.rs"]
mod caught_union_test;
#[cfg(test)]
#[path = "lower/checked_access_fault_catch_test.rs"]
mod checked_access_fault_catch_test;
#[cfg(test)]
#[path = "lower/checked_access_fault_channel_test.rs"]
mod checked_access_fault_channel_test;

#[cfg(test)]
#[path = "lower/cross_entropy_dispatch_test.rs"]
mod cross_entropy_dispatch_test;

#[cfg(test)]
#[path = "lower/sincos_test.rs"]
mod sincos_test;

#[cfg(test)]
#[path = "lower/nested_optional_pipeline_test.rs"]
mod nested_optional_pipeline_test;

#[cfg(test)]
#[path = "lower/range_lockstep_pipeline_test.rs"]
mod range_lockstep_pipeline_test;

#[cfg(all(test, feature = "private-tests"))]
#[path = "lower/decimal_switch_test.rs"]
mod decimal_switch_test;

#[cfg(test)]
#[path = "lower/exact_comparison_literal_test.rs"]
mod exact_comparison_literal_test;

#[cfg(test)]
#[path = "lower/never_call_test.rs"]
mod never_call_test;

#[cfg(test)]
#[path = "lower/failable_copy_test.rs"]
mod failable_copy_test;

#[cfg(test)]
#[path = "lower/intrinsic_copy_arg_test.rs"]
mod intrinsic_copy_arg_test;

#[cfg(test)]
#[path = "lower/byte_slice_view_jit_test.rs"]
mod byte_slice_view_jit_test;
#[cfg(test)]
#[path = "lower/byte_view_checked_helper_test.rs"]
mod byte_view_checked_helper_test;

#[cfg(test)]
#[path = "lower/list_tensor_distinct_shapes_test.rs"]
mod list_tensor_distinct_shapes_test;

#[cfg(test)]
#[path = "lower/interleaved_two_axis_test.rs"]
mod interleaved_two_axis_test;

#[cfg(test)]
#[path = "lower/tensor_permute_kernel_runner_test.rs"]
mod tensor_permute_kernel_runner_test;

#[cfg(test)]
#[path = "lower/tensor_topk_pipeline_test.rs"]
mod tensor_topk_pipeline_test;

#[cfg(test)]
#[path = "lower/optional_test.rs"]
mod optional_tests;

#[cfg(test)]
mod rope_policy_op_test;

#[cfg(test)]
#[path = "lower/unsupported_probe_test.rs"]
mod unsupported_probe_test;

#[cfg(test)]
#[path = "lower/assoc_size_refusal_test.rs"]
mod assoc_size_refusal_test;
#[cfg(test)]
#[path = "lower/assoc_size_test.rs"]
mod assoc_size_test;

#[cfg(test)]
#[path = "lower/ref_view_return_pipeline_test.rs"]
mod ref_view_return_pipeline_test;

/// Append hidden scalar carriers for a method's owner, local, and shadowed-owner size params.
fn add_method_size_carrier_params(builder: &mut FunctionBuilder<'_>, strukt: &HirStruct, method: &HirMethod) {
    let mut carrier_params: Vec<_> = strukt
        .type_params
        .iter()
        .filter(|owner| {
            !method
                .func
                .type_params
                .iter()
                .any(|param| param.name == owner.name)
        })
        .collect();
    carrier_params.extend(method.func.type_params.iter());
    builder.add_missing_size_carrier_params(&carrier_params, method.span);
    let shadowed_owners: Vec<_> = shadowed_owner_size_params(strukt, method)
        .into_iter()
        .map(|(_, owner)| owner)
        .collect();
    builder.add_missing_size_carrier_params(&shadowed_owners, method.span);
}

/// Owner sizes forwarded by a class constant and shadowed by a method parameter.
fn shadowed_owner_size_params<'a>(strukt: &'a HirStruct, method: &HirMethod) -> Vec<(usize, &'a HirTypeParam)> {
    strukt
        .type_params
        .iter()
        .enumerate()
        .filter(|(_, owner)| {
            owner.kind == radix_syntax::GenericParamKind::Size
                && method
                    .func
                    .type_params
                    .iter()
                    .any(|param| param.name == owner.name)
                && strukt.fields.iter().any(|field| {
                    field.is_static()
                        && field
                            .init
                            .as_ref()
                            .is_some_and(|init| matches!(init.kind, HirExpressionKind::Path(id) if id == owner.def_id))
                })
        })
        .collect()
}

#[cfg(test)]
#[path = "lower/exponent_only_float_classification_test.rs"]
mod exponent_only_float_classification_test;

#[cfg(test)]
#[path = "lower/conversion_fault_metadata_test.rs"]
mod conversion_fault_metadata_test;

#[cfg(test)]
#[path = "lower/scaled_contraction_pipeline_test.rs"]
mod scaled_contraction_pipeline_test;

#[cfg(test)]
#[path = "lower/bound_generator_test.rs"]
mod bound_generator_test;

/// Substitute every type retained by a scaled-contraction payload.
fn scaled_contract_types(
    contract: &mut radix_types::scaled_contraction::ScaledContraction,
    mut substitute: impl FnMut(TypeId) -> Option<TypeId>,
) -> bool {
    for ty in [
        &mut contract.peer,
        &mut contract.operand.weights,
        &mut contract.operand.scales,
        &mut contract.element,
    ] {
        let Some(updated) = substitute(*ty) else { return false };
        *ty = updated;
    }
    if let Some(ty) = &mut contract.operand.biases {
        let Some(updated) = substitute(*ty) else { return false };
        *ty = updated;
    }
    true
}

#[cfg(test)]
#[path = "lower/tensor_first_reduction_pipeline_test.rs"]
mod tensor_first_reduction_pipeline_test;

/// Substitute the types carried by a routed contraction.
fn routed_contract_types(
    contract: &mut radix_types::routed_contraction::RoutedContraction,
    mut substitute: impl FnMut(TypeId) -> Option<TypeId>,
) -> bool {
    for ty in [
        &mut contract.bank,
        &mut contract.ids,
        &mut contract.gates,
        &mut contract.x,
        &mut contract.result,
    ] {
        let Some(updated) = substitute(*ty) else { return false };
        *ty = updated;
    }
    true
}

/// Refresh routed extent evidence after shape substitution of its bank and ids types.
fn routed_contract_extents(
    contract: &mut radix_types::routed_contraction::RoutedContraction,
    types: &TypeTable,
) -> bool {
    use radix_types::{IndexExpr, Type, routed_contraction::RoutedAxis as AxisSize};
    let axes = |ty| match types.get(ty) {
        Type::Tensor(_, shape) => match types.get_index(*shape) {
            IndexExpr::Tuple(axes) => Some(axes.as_slice()),
            _ => None,
        },
        _ => None,
    };
    let (Some(bank), Some(ids)) = (axes(contract.bank), axes(contract.ids)) else {
        return false;
    };
    let ([e, out, input], [t, k]) = (bank, ids) else {
        return false;
    };
    for (slot, axis) in contract.extents.iter_mut().zip([e, t, k, out, input]) {
        *slot = match types.get_index(*axis) {
            IndexExpr::Literal(0) => return false,
            IndexExpr::Literal(n) => AxisSize::Literal(*n),
            IndexExpr::Param(symbol) => AxisSize::Parameter(*symbol),
            IndexExpr::Runtime(_) => AxisSize::Runtime,
            _ => return false,
        };
    }
    true
}

#[cfg(test)]
#[path = "lower/optional_update_pipeline_test.rs"]
mod optional_update_pipeline_test;

#[cfg(test)]
#[path = "lower/optional_mut_pipeline_test.rs"]
mod optional_mut_pipeline_test;

#[cfg(test)]
#[path = "lower/generic_method_pipeline_test.rs"]
mod generic_method_pipeline_test;

#[cfg(test)]
#[path = "lower/slice_lowering_test.rs"]
mod slice_lowering_test;

#[cfg(test)]
#[path = "lower/arena_test.rs"]
mod arena_test;

#[cfg(test)]
#[path = "lower/targeted_control_test.rs"]
mod targeted_control_test;

#[cfg(test)]
#[path = "lower/kernel_literal_conversion_test.rs"]
mod kernel_literal_conversion_test;
