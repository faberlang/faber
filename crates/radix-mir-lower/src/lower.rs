//! HIR-to-MIR lowering for one semantically analyzed module.
//!
//! `lower_analyzed_unit` reads a coherent `AnalyzedModuleApplicationView`: HIR, resolver,
//! type/symbol arenas, shape obligations, imports, and device/CLI/display facts from one analysis.
//! Required expression and callable types must already exist; this is not a typechecker. Types and
//! symbols synthesized here extend owned clones, leaving the analyzed input unchanged.
//!
//! This file coordinates context collection, callable/entry construction, monomorphization, shape
//! finalization, optional device composition, and validation. Child modules own expression,
//! statement, place, aggregate, and runtime-call lowering. `FunctionBuilder` tracks each body's
//! storage and control-flow frontier; unfinished blocks become `Unreachable` on extraction.
//!
//! Success returns `LoweredMirUnit`: a `ValidatedMir` program/context plus templates and side
//! tables that package linking must preserve. Function IDs are program-local; block/local/temp IDs
//! are function-local; semantic IDs and symbols require their matching arenas. Validation
//! establishes MIR well-formedness, not support by every target or correctness of runtime effects.
//!
//! Unsupported input, missing facts, construction errors, and invalid MIR return `MirError`
//! values, never a successful partial program. This module constructs data and diagnostics only: it
//! does not read files, launch tools, render diagnostics, or execute runtime calls. Semantic
//! analysis lives in `radix-semantic`; validation in `radix_mir::validate`; package merging in
//! `radix-program`. The runner, FMIR serializer, and Cranelift backend consume the resulting MIR.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCape, HirCasuArm, HirConst, HirConversioTarget, HirExpression,
    HirExpressionKind, HirField, HirFunction, HirId, HirItem, HirItemKind, HirIteraMode, HirLiteral, HirLocal,
    HirMethod, HirNonNullKind, HirObjectField, HirObjectKey, HirOptionalChainKind, HirParamMode, HirPattern,
    HirRangeKind, HirScribeKind, HirStatement, HirStatementKind, HirStruct, HirTypeParam, HirUnOp,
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
    MirDiagnosticKind, MirEdgePolicy, MirFilumCoordinate, MirFilumForm, MirFilumGroupKey, MirFilumGroupOp,
    MirFilumReduceOp, MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility, MirGenericBindings,
    MirIntrinsic, MirKernelShaderStage, MirKeyValueOperand, MirLaneOp, MirLayoutTable, MirLiftOp,
    MirLocal as MirLocalDecl, MirLocalId, MirMonomorphization, MirNamedOperand, MirOperand, MirOptionChainLink,
    MirOptionOp, MirOptionUnwrapMode, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirProvider, MirProviderKind, MirReduceOp, MirRuntimeCall, MirScanGroupAxis, MirScanGroupOp, MirScanOp,
    MirScanTotal, MirShapeBinding, MirShapeCheck, MirShapeExpr, MirShapeRelation, MirStatement, MirStatementKind,
    MirStructFieldDefaults, MirSwitchCase, MirSyntheticFunctionIdentity, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirTypeCheckOp, MirUnOp, MirValidationContext, MirValue, MirValueId, MirValueKind,
    MirVectorOp, ValidatedMir, dump_program, instantiate_existing_generic_type, terminator_successors,
    type_contains_param,
};
use radix_semantic::analyzed_application::AnalyzedModuleApplicationView;
use radix_semantic::cli::{CliDefault, CliOperand, CliOption, CliType};
use radix_semantic::file_interface::InterfaceConstValue;
use radix_semantic::{
    ConversionPair, IndexExpr, IndexId, NumericWidth, Primitive, RuntimeExtentId, RuntimeSizeBinding, ShapeRelation,
    ShapeRelationBoundary, Type, TypeId, TypeTable,
};
use radix_types::{MirCollectionOp, MirKernelBuiltin, SemanticMutability};
use register_lift::LaneSource;
use std::sync::{Arc, Mutex};

mod aggregate;
mod async_surface;
mod callable;
mod collection_higher_order;

mod context;
mod control;
mod conversio_route;
/// Typed expression dispatch and its visitor contract.
pub mod expr;
mod fractus_potentia;
mod item;
/// Device lane-region preparation and MIR construction.
pub mod lane_form;
/// Local generic instantiation and concrete shape finalization.
pub mod monomorphize;
/// Generic instantiation after package identity and arena merging.
pub mod package_instantiate;
/// Addressable expression projection and nullable-place adaptation.
pub mod place;
mod register_lift;
/// Runtime intrinsic, provider, and synthetic-helper construction.
pub mod runtime;
mod scan;
mod scan_device;
mod stmt;
mod tensor_lift;
mod union_dispatch;

use context::{LoweringContextMaps, function_param_map, struct_field_map};
use expr::HirExpressionLoweringVisitor;
use item::ItemLoweringPass;
/// Package-instantiation APIs and route metadata; implemented in `package_instantiate`.
pub use package_instantiate::{
    ImportedDeviceIndex, ImportedDeviceRegistration, ImportedDeviceRoute, PackageStructMetadata,
    instantiate_merged_generic_calls, instantiate_merged_generic_calls_with_devices,
    instantiate_merged_generic_calls_with_devices_and_metadata,
    instantiate_merged_generic_calls_with_tensor_edge_policy,
};
use runtime::SyntheticHelperKey;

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

impl LoweredMirUnit<'_> {
    /// Consume the carrier and return a replacement only after the patch passes validation.
    ///
    /// Only the program is patched; the validation context and auxiliary tables are retained. The
    /// caller must preserve their agreement with changed functions and identities.
    ///
    /// # Errors
    /// Returns the patch error or validation errors; the consumed carrier is not recoverable.
    pub fn patch_program<E>(
        self,
        patch: impl FnOnce(&mut MirProgram) -> Result<(), E>,
    ) -> Result<Self, PatchProgramError<E>> {
        let Self {
            interner,
            monomorphizations,
            closure_environments,
            device_function_metadata,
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
    /// `true` for a size (`magnitudo`) parameter, `false` for a type (`typus`) parameter.
    pub is_shape: bool,
    /// Formal shape witness in the matching index arena, or `None` if none was recorded. Runtime
    /// actual values stay on call operands and do not specialize the body by value.
    pub runtime_witness: Option<IndexId>,
}

/// Checked tensor edge-policy selector; custom callback IDs remain semantic definitions until
/// linking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirTensorEdgePolicySelector {
    /// Compiler-owned shape-aware policy.
    Builtin(MirBuiltinEdgePolicy),
    /// Zero-field custom policy with checked callback definitions.
    Custom {
        /// Nominal custom policy definition.
        policy_def: DefId,
        /// Required coordinate-remapping callback definition.
        remap: DefId,
        /// Optional element-transform callback; `None` means remapping only.
        transform: Option<DefId>,
    },
}

/// Arena-independent type identity for checked tensor policy providers.
///
/// Aliases are erased; nested components retain order, except record fields are sorted by name.
/// Only supported closed types are representable. Definitions still need package remapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeTypeIdentity {
    /// Semantic primitive, independent of a type-arena index.
    Primitive(Primitive),
    /// Compiler-owned edge-policy type.
    BuiltinPolicy(radix_types::BuiltinTensorEdgePolicy),
    /// Nominal struct definition.
    Struct(DefId),
    /// Nominal enum definition.
    Enum(DefId),
    /// Nominal interface definition.
    Interface(DefId),
    /// Generic base and arguments in application order.
    Applied(Box<Self>, Vec<MirTensorEdgeAppliedArg>),
    /// List element type; no capacity or live length is encoded.
    Array(Box<Self>),
    /// Nullable payload type.
    Option(Box<Self>),
    /// Access posture and referent type.
    Ref(SemanticMutability, Box<Self>),
    /// Tensor element type and closed shape.
    Tensor(Box<Self>, MirTensorEdgeShapeIdentity),
    /// Register-vector element type and closed shape.
    Vector(Box<Self>, MirTensorEdgeShapeIdentity),
    /// Register-matrix element type and closed shape.
    Matrix(Box<Self>, MirTensorEdgeShapeIdentity),
    /// Sparse-tensor element type and closed shape.
    Sparsa(Box<Self>, MirTensorEdgeShapeIdentity),
    /// Numeric family and width, including scaled decimal widths.
    SizedNumeric(Primitive, NumericWidth),
    /// Wrapping integer width.
    ModularWord(NumericWidth),
    /// Saturating integer width.
    SaturatingWord(NumericWidth),
    /// Floating-point policy and width.
    PolicyFloat(radix_types::FloatPolicy, NumericWidth),
    /// Time-value precision.
    SizedInstans(radix_types::InstansPrecision),
    /// Tuple member types in position order.
    Tuple(Vec<Self>),
    /// Union members in arena-provided order; not re-sorted here.
    Union(Vec<Self>),
    /// Intersection members in arena-provided order.
    Intersection(Vec<Self>),
    /// Fields sorted by resolved name so interner and hash-map order do not affect identity.
    Record(Vec<(String, Self)>),
}

/// A statically closed shape inside a concrete tensor-valued element or policy type argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeShapeIdentity {
    /// Closed non-negative size value, not an index-arena ID.
    Literal(u64),
    /// Shape components in dimension order.
    Tuple(Vec<Self>),
}

/// An applied type argument, with size terms represented by closed values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeAppliedArg {
    /// Closed type argument.
    Type(MirTensorEdgeTypeIdentity),
    /// Closed size argument.
    Size(MirTensorEdgeShapeIdentity),
}

/// A checked policy provider available to concrete generic specializations. The callback signatures
/// were checked against the element type during semantic discharge; package MIR rechecks the final
/// method MIDs and tensor rank after substitution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirTensorEdgePolicyProvider {
    /// Concrete selector identity (builtin tag or custom source nominal).
    pub selector: MirTensorEdgePolicySelector,
    /// Exact custom policy type. Builtins are universal and use `None`.
    pub policy_type: Option<MirTensorEdgeTypeIdentity>,
    /// Exact tensor element type accepted by a custom transform. Builtins are universal and use
    /// `None`.
    pub element_type: Option<MirTensorEdgeTypeIdentity>,
    /// Statically known tensor rank accepted by the semantic policy check.
    pub rank: usize,
}

/// One symbolic `limes<P>()` site in a generic MIR template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirTensorLimesTemplate {
    /// Template source identity, rewritten to the package namespace at link.
    pub source: DefId,
    /// Destination temporary used to locate this runtime call in a clone.
    pub destination: MirTempId,
    /// Zero-based index among typus arguments in the monomorphization key.
    pub policy_type_argument: usize,
    /// Statically known tensor rank.
    pub rank: usize,
}

/// Cross-module provider and deferred-site facts; empty vectors mean no such facts were collected.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirTensorEdgePolicyMetadata {
    /// Supported concrete providers collected from this module; package linking combines module
    /// tables.
    pub providers: Vec<MirTensorEdgePolicyProvider>,
    /// Deferred sites retained for template clones; empty when no symbolic policy calls remain.
    pub generic_limes: Vec<MirTensorLimesTemplate>,
}

/// Deduplicate portable providers; skip deferred selectors and custom types without closed
/// identities.
fn portable_tensor_edge_policy_providers(
    policies: &radix_hir::TensorEdgePolicyTable,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<MirTensorEdgePolicyProvider> {
    let mut providers = Vec::new();
    for provider in &policies.provider_impls {
        let (selector, policy_type, element_type) = match provider.policy {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => (
                MirTensorEdgePolicySelector::Builtin(match policy {
                    radix_types::BuiltinTensorEdgePolicy::Clamp => MirBuiltinEdgePolicy::Clamp,
                    radix_types::BuiltinTensorEdgePolicy::Reflect => MirBuiltinEdgePolicy::Reflect,
                    radix_types::BuiltinTensorEdgePolicy::Wrap => MirBuiltinEdgePolicy::Wrap,
                }),
                None,
                None,
            ),
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => {
                let (Some(policy_type), Some(element_type)) = (
                    portable_tensor_edge_type_identity(types, interner, provider.policy_type),
                    portable_tensor_edge_type_identity(types, interner, provider.element_type),
                ) else {
                    continue;
                };
                (
                    MirTensorEdgePolicySelector::Custom { policy_def, remap, transform },
                    Some(policy_type),
                    Some(element_type),
                )
            }
            radix_hir::ResolvedTensorEdgePolicy::Deferred { .. } => continue,
        };
        let portable = MirTensorEdgePolicyProvider { selector, policy_type, element_type, rank: provider.rank };
        if !providers.contains(&portable) {
            providers.push(portable);
        }
    }
    providers
}

/// Erase arena IDs recursively; `None` rejects unsupported types or non-closed nested arguments.
fn portable_tensor_edge_type_identity(
    types: &TypeTable,
    interner: &Interner,
    ty: TypeId,
) -> Option<MirTensorEdgeTypeIdentity> {
    use radix_types::AppliedArg;

    let identity = match types.get(ty) {
        Type::Primitive(primitive) => MirTensorEdgeTypeIdentity::Primitive(*primitive),
        Type::TensorEdgePolicy(policy) => MirTensorEdgeTypeIdentity::BuiltinPolicy(*policy),
        Type::Struct(definition) => MirTensorEdgeTypeIdentity::Struct(*definition),
        Type::Enum(definition) => MirTensorEdgeTypeIdentity::Enum(*definition),
        Type::Interface(definition) => MirTensorEdgeTypeIdentity::Interface(*definition),
        Type::Alias(_, inner) => return portable_tensor_edge_type_identity(types, interner, *inner),
        Type::Applied(base, args) => MirTensorEdgeTypeIdentity::Applied(
            Box::new(portable_tensor_edge_type_identity(types, interner, *base)?),
            args.iter()
                .map(|argument| match argument {
                    AppliedArg::Type(ty) => Some(MirTensorEdgeAppliedArg::Type(portable_tensor_edge_type_identity(
                        types, interner, *ty,
                    )?)),
                    AppliedArg::Size(shape) => Some(MirTensorEdgeAppliedArg::Size(
                        portable_tensor_edge_shape_identity(types, *shape)?,
                    )),
                })
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Array(element) => {
            MirTensorEdgeTypeIdentity::Array(Box::new(portable_tensor_edge_type_identity(types, interner, *element)?))
        }
        Type::Option(element) => {
            MirTensorEdgeTypeIdentity::Option(Box::new(portable_tensor_edge_type_identity(types, interner, *element)?))
        }
        Type::Ref(mutability, referent) => MirTensorEdgeTypeIdentity::Ref(
            *mutability,
            Box::new(portable_tensor_edge_type_identity(types, interner, *referent)?),
        ),
        Type::Tensor(element, shape) => MirTensorEdgeTypeIdentity::Tensor(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Vector(element, shape) => MirTensorEdgeTypeIdentity::Vector(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Matrix(element, shape) => MirTensorEdgeTypeIdentity::Matrix(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Sparsa(element, shape) => MirTensorEdgeTypeIdentity::Sparsa(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::SizedNumeric(primitive, width) => MirTensorEdgeTypeIdentity::SizedNumeric(*primitive, *width),
        Type::ModularWord(width) => MirTensorEdgeTypeIdentity::ModularWord(*width),
        Type::SaturatingWord(width) => MirTensorEdgeTypeIdentity::SaturatingWord(*width),
        Type::PolicyFloat(policy, width) => MirTensorEdgeTypeIdentity::PolicyFloat(*policy, *width),
        Type::SizedInstans(precision) => MirTensorEdgeTypeIdentity::SizedInstans(*precision),
        Type::Tuple(items) => MirTensorEdgeTypeIdentity::Tuple(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Union(items) => MirTensorEdgeTypeIdentity::Union(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Intersection(items) => MirTensorEdgeTypeIdentity::Intersection(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Record(fields) => portable_tensor_edge_record_identity(types, interner, fields)?,
        // A ranged cell has no portable tensor-edge identity.
        Type::RangedInt { .. }
        | Type::BoundedArray { .. } | Type::RangedArray { .. }
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::BoundedTextus { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedOcteti { .. }
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Set(_)
        | Type::Promissum(_)
        | Type::PromissumFailable(_, _)
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Atomic(_)
        | Type::Intervallum(..)
        // Bits have no tensor-edge provider identity.
        | Type::Bits(_)
        | Type::Func(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => return None,
    };
    Some(identity)
}

/// Resolve field names and sort them so hash-map/interner allocation order cannot change equality.
fn portable_tensor_edge_record_identity(
    types: &TypeTable,
    interner: &Interner,
    fields: &FxHashMap<Symbol, TypeId>,
) -> Option<MirTensorEdgeTypeIdentity> {
    let mut fields = fields
        .iter()
        .map(|(name, field_ty)| {
            Some((
                interner.resolve(*name).to_owned(),
                portable_tensor_edge_type_identity(types, interner, *field_ty)?,
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    fields.sort_by(|left, right| left.0.cmp(&right.0));
    Some(MirTensorEdgeTypeIdentity::Record(fields))
}

/// Copy literal and tuple sizes; symbolic, runtime, and unevaluated arithmetic sizes are not
/// portable.
fn portable_tensor_edge_shape_identity(types: &TypeTable, shape: IndexId) -> Option<MirTensorEdgeShapeIdentity> {
    match types.get_index(shape) {
        IndexExpr::Literal(value) => Some(MirTensorEdgeShapeIdentity::Literal(*value)),
        IndexExpr::Tuple(items) => Some(MirTensorEdgeShapeIdentity::Tuple(
            items
                .iter()
                .map(|item| portable_tensor_edge_shape_identity(types, *item))
                .collect::<Option<Vec<_>>>()?,
        )),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}

/// Kernel representation policy, defined by `radix_types::KernelLowering`.
pub use radix_types::KernelLowering;

/// Optional-argument metadata for a package-linked callee absent from local HIR maps.
///
/// The package caller must transplant default-expression IDs, types, and symbols into this module's
/// namespace. Entries follow callee parameter order.
#[derive(Debug, Clone)]
pub struct ImportedCallableParam {
    /// Whether omission is permitted without an explicit default expression.
    pub optional: bool,
    /// Expression evaluated at an omitted argument site; `None` means no explicit default.
    pub default: Option<HirExpression>,
}

/// Caller-supplied lowering policy and CLI/import facts for the analyzed module.
///
/// `Default` selects device-form kernels, empty maps, and no CLI adapter. Map keys and payload IDs
/// must belong to the analyzed module. This does not select or prove support by a backend.
#[derive(Default)]
pub struct MirLoweringOptions {
    /// How `@ kernel` functions lower; see [`KernelLowering`].
    pub kernel_lowering: KernelLowering,
    /// Parsed CLI field values keyed by record type; an entry takes precedence over descriptor
    /// fields unless adapter mode is active. An empty map requests descriptor defaults.
    pub cli_parsed_record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    /// Descriptor-derived CLI fields keyed by record type. `lower_analyzed_unit` rebuilds this map
    /// from the analyzed CLI descriptor, replacing any supplied value.
    pub cli_record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    /// Use runtime-filled field temporaries instead of parsed or descriptor values. The caller's
    /// adapter must initialize those temporaries before record construction.
    pub cli_adapter_active: bool,
    /// Caller-resolved stage bindings, consulted when HIR flags yield no stage. Keys are function
    /// definitions; no stage spelling is parsed by this module.
    pub stage_bindings: Arc<FxHashMap<DefId, MirKernelShaderStage>>,
    /// Parameter-order omission/default metadata keyed by package-linked synthetic callee
    /// definition.
    pub imported_function_params: Arc<FxHashMap<DefId, Vec<ImportedCallableParam>>>,
    /// Whether the range-walk increment guard may materialize the default
    /// `numerus` carrier's edges as `i64::MAX`/`i64::MIN` constants.
    ///
    /// The exact i64-edge corpus walk needs the guard on every native
    /// backend (they trap a numerus `+` whose result does not fit), so the
    /// default guards. A target whose scalar cannot hold an `i64` constant —
    /// BASIC's floats carry a 32-bit mantissa — omits it: a float add cannot
    /// trap, and the edge constant would be refused at emit time. A sized
    /// `numerus` width always guards at its own edges, which fit its own
    /// carrier; an `inf` binder never guards (its walk is exact past the
    /// 64-bit edges).
    pub range_guard_i64_edges: RangeGuardI64Edges,
}

/// Whether the default `numerus` (i64) range walk carries the carrier-edge
/// increment guard; see [`MirLoweringOptions::range_guard_i64_edges`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RangeGuardI64Edges {
    /// Guard the default `numerus` walk at the `i64` carrier edges.
    #[default]
    Guard,
    /// Lower the default `numerus` walk unguarded, for targets whose scalar
    /// cannot hold an `i64` constant (BASIC's 32-bit float mantissa).
    Omit,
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
        /// Outer array type; its element type supplies each row's array type.
        ty: MirType,
        /// One inner array per row; an empty vector constructs an empty outer array.
        rows: Vec<Vec<MirOperand>>,
    },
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
/// before body lowering. No partially lowered carrier is returned.
pub fn lower_analyzed_unit(
    unit: AnalyzedModuleApplicationView<'_>,
    options: MirLoweringOptions,
) -> Result<LoweredMirUnit<'_>, Vec<MirError>> {
    // Lowering-owned extension arena: one clone of the analyzed table per call; every synthesized
    // shape below interns into this table, never into the unit's.
    let mut types = clone_lowering_type_table(unit)?;
    // Same law for the interner: lowering-added runtime and diagnostic symbols intern into this
    // clone, so the analyzed unit's interner keeps exactly the symbols upstream phases produced.
    let mut interner = unit.interner.clone();
    // The snapshot carries only the arena; the ordering-contract fact rides along for
    // monomorphization's bound dispatch.
    types.ordering_contract = unit.types.ordering_contract;
    scan::ensure_scan_types(unit.hir, &mut types);
    ensure_map_iteration_array_types(&mut types);
    ensure_itera_coordinate_array_types(unit.hir, &mut types);
    ensure_enum_iteration_array_types(unit.hir, &mut types);
    ensure_intervallum_iteration_array_types(unit.hir, &mut types);
    ensure_tensor_bracket_index_array_types(unit.hir, &mut types);
    ensure_runtime_extent_shape_array_type(&mut types);
    ensure_applied_genus_self_types(unit.hir, &mut types);
    if options.kernel_lowering == KernelLowering::Device {
        lane_form::ensure_lane_word_type(&mut types);
    }
    // The layout table is rebuilt after monomorphization's shape finalization so it covers the
    // concrete shapes/type graph the instances carry.
    prepare_mir_lowering_interner(&mut interner);
    // Descriptor defaults let CLI records lower without parsed argv. Adapter temps take priority,
    // then parsed fields keyed by record type, then these defaults.
    let cli_record_fields_by_type = cli_descriptor_record_fields_by_type(unit, &mut interner, &mut types);
    let empty_textus = interner.intern("");
    let diagnostics = DiagnosticSymbols {
        format_templates: [interner.intern("§"), interner.intern("§ §"), interner.intern("§ § §")],
        separator: interner.intern(" "),
        nihil: interner.intern(&unit.display_tokens.none),
        lockstep_length_mismatch: interner.intern("itera lockstep sources must have equal length"),
        ordo_no_member: interner.intern("no ordo member has this value"),
        potentia_negative_exponent: interner.intern("numerus potentia failed: negative exponent"),
        range_step_not_positive: interner.intern("range step must be positive"),
        map_changed_size: interner.intern("map changed size during iteration"),
        ponde_invalid_index: interner.intern(radix_runtime_contract::tensor::ERR_PONDE_INVALID_INDEX),
        accipe_invalid_index: interner.intern(radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX),
        at_out_of_range: interner.intern("at: index out of range or key missing"),
        slice_out_of_range: interner.intern("slice_out_of_range § § §"),
        take_out_of_range: interner.intern("take_out_of_range § §"),
        ranged_push_past_maximum: interner.intern("list length range: push past the maximum"),
        ranged_remove_below_minimum: interner.intern("list length range: removal below the minimum"),
    };
    let kernel_lowering = options.kernel_lowering;
    let mut lowerer = MirLowerer {
        unit,
        types: &types,
        interner: &interner,
        options: MirLoweringOptions { cli_record_fields_by_type, ..options },
        empty_textus,
        diagnostics,
        errors: Vec::new(),
        functions: Vec::new(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        pending_tensor_limes: Arc::new(Mutex::new(Vec::new())),
        deferred_tensor_limes: Vec::new(),
        struct_field_types: None,
    };
    lowerer.lower();

    let lowering_errors = std::mem::take(&mut lowerer.errors);
    if lowering_errors.is_empty() {
        let monomorphize::MonomorphizeOutput {
            monomorphizations,
            templates: generic_templates,
            generic_params,
            tensor_limes_templates,
        } = lowerer.monomorphize();
        let monomorphization_errors = std::mem::take(&mut lowerer.errors);
        if !monomorphization_errors.is_empty() {
            return Err(monomorphization_errors);
        }
        let functions = std::mem::take(&mut lowerer.functions);
        let closure_environments = std::mem::take(&mut lowerer.closure_environments);
        let mut device_function_metadata = std::mem::take(&mut lowerer.device_function_metadata);
        let lowering_interner = interner.clone();
        drop(lowerer);
        let mut program = MirProgram { functions };
        // Shape substitution interns the concrete shapes/types each instance carries into the
        // lowering-owned arena before layouts and validation read them back.
        finalize_lowered_shapes(unit, &mut types, &mut program, &monomorphizations)?;
        // Host form preserves ordinary copies/calls; only device form checks and composes
        // fragments.
        if kernel_lowering == KernelLowering::Device {
            apply_device_form_lowering(
                unit,
                &types,
                &interner,
                &mut program,
                &monomorphizations,
                &device_function_metadata,
                &generic_templates,
            )?;
        }
        attach_backend_refusals(unit, &program, &mut device_function_metadata);
        // The display tokens the file holding the unit prints through: its own locale pack's words.
        let display_tokens = unit.display_tokens.clone();
        let (validated, imported_device_routes, tensor_edge_policy_providers) =
            build_lowering_validation(unit, program, types, &interner, &display_tokens, &closure_environments)?;
        Ok(LoweredMirUnit {
            interner: lowering_interner,
            monomorphizations,
            closure_environments,
            device_function_metadata,
            generic_templates,
            generic_params,
            tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata {
                providers: tensor_edge_policy_providers,
                generic_limes: tensor_limes_templates,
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

/// Copy denied portable-backend reports into device metadata using each row's parent function.
/// Missing source/report rows stay unchanged; emitters can refuse without retaining semantic
/// reports.
fn attach_backend_refusals(
    unit: AnalyzedModuleApplicationView<'_>,
    program: &MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
) {
    use radix_mir::device::{MirDeviceBackend, MirRefusedBackends};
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
        for report in requirement
            .target_reports
            .iter()
            .filter(|report| !report.admitted)
        {
            let backend = match report.target {
                Target::MirAmd => MirDeviceBackend::Amd,
                Target::MirMetal => MirDeviceBackend::Metal,
                Target::MirWgsl => MirDeviceBackend::Wgsl,
                _ => continue,
            };
            refused = refused.with(backend);
        }
        row.refused_backends = refused;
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
    types: &mut TypeTable,
    program: &mut MirProgram,
    monomorphizations: &[MirMonomorphization],
) -> Result<(), Vec<MirError>> {
    let errors =
        monomorphize::finalize_monomorphized_shapes(unit.hir, types, &mut program.functions, monomorphizations);
    if errors.is_empty() {
        return Ok(());
    }
    Err(errors)
}

/// Lower output copies, check fragment instances, then compose helpers while retaining public
/// entries.
fn apply_device_form_lowering(
    unit: AnalyzedModuleApplicationView<'_>,
    types: &TypeTable,
    interner: &Interner,
    program: &mut MirProgram,
    monomorphizations: &[MirMonomorphization],
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    generic_templates: &[MirFunction],
) -> Result<(), Vec<MirError>> {
    // Composition needs all device roles, including private helpers; public entry selection is
    // separate.
    let roles = radix_mir::device_roles_from_hir(unit.hir);
    // `⇇` on a device function lowers as the output-buffer store the recipes already write; the
    // host keeps the storage-preserving copy. Host kernel lowering keeps the host copy for every
    // function.
    for function in &mut program.functions {
        if function
            .source
            .is_some_and(|source| roles.contains_key(&source))
        {
            radix_mir::device_copy_into::lower_device_copy_into(function);
        }
    }
    // Keep public launch entries as symbols even when called internally; prune composed private
    // helpers.
    let launch_entries = radix_mir::device_entry_roles_from_hir(unit.hir, interner)
        .into_iter()
        .filter(|(_, role)| *role == radix_mir::MirDeviceRole::Kernel)
        .map(|(source, _)| source)
        .collect::<FxHashSet<_>>();
    let layouts = MirLayoutTable::from_types(types);
    let summaries =
        radix_semantic::passes::fragment_definition::check(unit.hir, unit.resolver, types, interner).summaries;
    let instantiation_errors = super::fragment_instantiation::check_with_metadata(
        &program.functions,
        monomorphizations,
        &layouts,
        types,
        &roles,
        Some(&summaries),
        device_function_metadata,
    );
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
        generic_templates,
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
    types: TypeTable,
    interner: &Interner,
    display_tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
    closure_environments: &[MirClosureEnvironment],
) -> Result<LoweringValidation<'a>, Vec<MirError>> {
    let mut maps = LoweringContextMaps::collect(unit);
    // Transfer the module-owned route map exactly once rather than dropping it with the rest of the
    // walk.
    let imported_device_routes = maps.take_imported_device_routes();
    let mut validation = maps.validation;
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
        portable_tensor_edge_policy_providers(unit.tensor_edge_policies, &types, interner);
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
    matches!(
        intrinsic,
        MirIntrinsic::Diagnostic(_) | MirIntrinsic::FormatString { .. } | MirIntrinsic::FormatValue { .. }
    )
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
    for template in ["", "§", "§ §", "§ § §", " ", "nihil", "processus", "argv"] {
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
    } else if matches!(option.ty, CliType::Octeti) {
        if option.default.is_some() {
            // A defaulted octeti option is a non-optional `list<b8>`; the runtime rebinds the bytes
            // from argv.
            MirRuntimeRecordValue::Array { ty: MirType::semantic(types.octeti_list()), items: Vec::new() }
        } else {
            MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Nil))
        }
    } else if matches!(option.ty, CliType::ListaTextus | CliType::ListaNumerus) {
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
    if matches!(operand.ty, CliType::Octeti) && !operand.rest {
        // An octeti operand is one `list<b8>` array; the runtime rebinds the bytes from argv.
        MirRuntimeRecordValue::Array { ty: MirType::semantic(types.octeti_list()), items: Vec::new() }
    } else if operand.rest || matches!(operand.ty, CliType::ListaTextus | CliType::ListaNumerus) {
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
        CliType::Textus | CliType::Ignotum | CliType::ListaTextus => types.primitive(Primitive::Textus),
        CliType::Numerus | CliType::ListaNumerus => types.primitive(Primitive::Numerus),
        CliType::Fractus => types.primitive(Primitive::Fractus),
        CliType::Bivalens => types.primitive(Primitive::Bivalens),
        CliType::Octeti => types.octeti_list(),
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
        CliType::Textus | CliType::Ignotum => MirConstant::String(interner.intern("")),
        CliType::Numerus => MirConstant::Int(0),
        CliType::Fractus => MirConstant::Float(0.0),
        CliType::Bivalens => MirConstant::Bool(false),
        // List-shaped fields (including octeti, a `list<b8>`) are always array aggregates in the
        // record; a zero constant is only reachable for a non-list fallback path.
        CliType::Octeti | CliType::ListaTextus | CliType::ListaNumerus => MirConstant::Nil,
    };
    MirOperand::Constant(constant)
}

/// Lower with default options and render validated MIR for inspection, without executing it.
///
/// # Errors
/// Forwards `lower_analyzed_unit` failures; no dump is returned on rejection.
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
        let numerus = types.primitive(Primitive::Numerus);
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
            .map(|param| {
                if param.is_typus() {
                    AppliedArg::Type(types.intern(Type::Param(param.name)))
                } else {
                    AppliedArg::Size(size_param_index(types, param.name))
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
                HirExpressionKind::Itera { iter, .. } => {
                    self.collect_shaped_element(iter);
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
        let numerus = types.primitive(Primitive::Numerus);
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
            if let HirExpressionKind::Itera { iter, .. } = &expr.kind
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

/// Pre-intern element lists for `itera ab` over interval values; literal ranges use direct CFG
/// lowering.
fn ensure_intervallum_iteration_array_types(hir: &radix_hir::HirModule, types: &mut TypeTable) {
    struct IntervallumIterationCollector<'a> {
        types: &'a TypeTable,
        elements: FxHashSet<TypeId>,
    }

    impl HirVisitor for IntervallumIterationCollector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Itera { mode, iter, .. } = &expr.kind
                && matches!(mode, HirIteraMode::Ab)
                && !matches!(&iter.kind, HirExpressionKind::Intervallum { .. })
                && let Some(ty) = iter.ty
                && let Type::Intervallum(bound, _) = self.types.get(ty)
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
    fn index_has_range(index: &HirExpression) -> bool {
        match &index.kind {
            HirExpressionKind::Intervallum { .. } => true,
            HirExpressionKind::Array(elements) => elements.iter().any(|element| {
                matches!(
                    element,
                    HirArrayElement::Expr(slot)
                        if matches!(slot.kind, HirExpressionKind::Intervallum { .. })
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
                let object_is_coordinate = object
                    .ty
                    .is_some_and(|ty| radix_semantic::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty));
                let index_is_list = index
                    .ty
                    .is_some_and(|ty| radix_semantic::tensor_bracket::is_bracket_index_list_type(self.types, ty));
                // Ranges lack entry-list types in HIR. Slice lowering needs numeric axis entries
                // and boolean flags, but its read-only arena lookup cannot intern them later.
                if object_is_coordinate && index_has_range(index) {
                    self.elements
                        .insert(self.types.primitive(Primitive::Numerus));
                    self.elements
                        .insert(self.types.primitive(Primitive::Bivalens));
                }
                if object_is_coordinate
                    && !index_is_list
                    && let Some(index_ty) = index.ty
                {
                    self.elements.insert(index_ty);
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
    format_templates: [Symbol; 3],
    separator: Symbol,
    /// Absent-option display text from the analyzed file's display tokens, not a hard-coded type
    /// name.
    nihil: Symbol,
    /// Lockstep `itera ex` runtime admission message: the fail-closed equal-length guard's panic
    /// textus.
    lockstep_length_mismatch: Symbol,
    /// Failed `numerus ↦ Ordo` payload: no member has the value.
    ordo_no_member: Symbol,
    /// Integer `potentia` with a negative exponent: the arithmetic trap's panic textus.
    potentia_negative_exponent: Symbol,
    /// A range step that is zero or negative at run time: the stride guard's panic textus.
    range_step_not_positive: Symbol,
    /// Bracket store added a key to a map while a loop over it ran.
    map_changed_size: Symbol,
    /// The checked `ponde` store's out-of-range error textus: the runtime-contract message the
    /// fatal index form also reports.
    ponde_invalid_index: Symbol,
    /// The checked `accipe` read's out-of-range error textus.
    accipe_invalid_index: Symbol,
    /// The `at` read's (la `apud`) out-of-range index / missing key textus.
    at_out_of_range: Symbol,
    /// The list `slice` window's (la `sectio`) fault payload template: the fault kind plus start,
    /// end and list length as data.
    slice_out_of_range: Symbol,
    /// The list `take` trim's (la `prima`) fault payload template: the fault kind plus count and
    /// list length as data.
    take_out_of_range: Symbol,
    /// A push past the maximum of a list length range.
    ranged_push_past_maximum: Symbol,
    /// A removal below the minimum of a list length range.
    ranged_remove_below_minimum: Symbol,
}

/// Whole-module coordinator; owns emitted functions/errors while borrowing lowering-owned arenas.
struct MirLowerer<'a> {
    unit: AnalyzedModuleApplicationView<'a>,
    /// Lowering-owned extension arena (a per-call clone of `unit.types` that this lowering alone
    /// extends). Every type read during the walk goes through this table so synthesized shapes
    /// resolve like analyzed ones.
    types: &'a TypeTable,
    /// Lowering-owned interner clone: same law as [`Self::types`] for the runtime/diagnostic
    /// symbols lowering interns.
    interner: &'a Interner,
    options: MirLoweringOptions,
    empty_textus: Symbol,
    diagnostics: DiagnosticSymbols,
    errors: Vec<MirError>,
    functions: Vec<MirFunction>,
    closure_environments: Vec<MirClosureEnvironment>,
    device_function_metadata: MirDeviceFunctionMetadataMap,
    /// Custom policy callbacks are resolved after all source callables have MIR ids. Nested
    /// builders share this queue; final MIR carries MIDs only.
    pending_tensor_limes: Arc<Mutex<Vec<PendingTensorLimes>>>,
    /// Deferred generic policy selectors retained until each concrete generic body is cloned and
    /// its typus arguments are known.
    deferred_tensor_limes: Vec<PendingTensorLimes>,
    /// Struct field types collected during the body-lowering walk and retained for generic
    /// monomorphization, avoiding a second HIR traversal.
    struct_field_types: Option<Arc<FxHashMap<DefId, FxHashMap<Symbol, MirType>>>>,
}

/// A placeholder runtime call located by function and destination until callback IDs are assigned.
#[derive(Debug, Clone, Copy)]
struct PendingTensorLimes {
    function: MirFunctionId,
    destination: MirTempId,
    dispatch: PendingTensorLimesDispatch,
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
}

/// Signature/error/device inputs for one callable; methods add a receiver before declared
/// parameters.
struct CallableLoweringConfig<'input> {
    error_ty: Option<MirType>,
    parent_function_id: MirFunctionId,
    device_role: Option<MirDeviceRole>,
    target: CallableLoweringTarget<'input>,
    def_id: DefId,
}

/// Source body and receiver metadata needed to share free-function and method construction.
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
    struct_fields: Arc<FxHashMap<DefId, Vec<&'unit HirField>>>,
    struct_field_types: Arc<FxHashMap<DefId, FxHashMap<radix_lexer::Symbol, MirType>>>,
    function_params: Arc<FxHashMap<DefId, Vec<context::CallableParamMeta<'unit>>>>,
    empty_textus: Symbol,
    diagnostics: DiagnosticSymbols,
}

impl<'a> MirLowerer<'a> {
    /// Collect maps before bodies so later declarations resolve; lower items, then optional entry,
    /// then resolve concrete callback placeholders once source function IDs exist.
    fn lower(&mut self) {
        let context_maps = LoweringContextMaps::collect(self.unit);
        let struct_fields = Arc::new(struct_field_map(self.unit));
        let struct_field_types = Arc::new(context_maps.validation.struct_fields.clone());
        self.struct_field_types = Some(Arc::clone(&struct_field_types));
        let function_params = Arc::new(function_param_map(self.unit));
        let body_ctx = BodyLoweringContext {
            context_maps: &context_maps,
            struct_fields,
            struct_field_types,
            function_params,
            empty_textus: self.empty_textus,
            diagnostics: self.diagnostics,
        };
        ItemLoweringPass::new(self, &body_ctx).lower_items();

        if let Some(entry) = &self.unit.hir.entry {
            self.lower_entry(entry, &body_ctx);
        }
        self.resolve_pending_tensor_limes();
    }

    /// Replace the private lowering placeholders for custom `limes` calls with callback MIDs after
    /// all source functions have been assigned IDs. Missing callback bodies or call destinations
    /// fail closed before MIR validation/serialization.
    fn resolve_pending_tensor_limes(&mut self) {
        let pending = if let Ok(mut pending) = self.pending_tensor_limes.lock() {
            std::mem::take(&mut *pending)
        } else {
            self.errors.push(MirError::unsupported(
                Span::default(),
                "tensor limes callback queue was poisoned during lowering",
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
                    "custom tensor limes remap callback has no lowered function",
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
                            "custom tensor limes transform callback has no lowered function",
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
                    "custom tensor limes call has no containing function",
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
                        && matches!(&call.intrinsic, MirIntrinsic::TensorLimes(MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp)))
                )
            });
            let Some(statement) = statement else {
                self.errors.push(MirError::unsupported(
                    pending.span,
                    "custom tensor limes placeholder was not found in its lowered function",
                ));
                continue;
            };
            if let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind {
                call.intrinsic = MirIntrinsic::TensorLimes(MirEdgePolicy::Custom { policy_def, remap, transform });
            }
        }
    }

    /// Compute shader stage from HIR function flags and emit a diagnostic when conflicting
    /// annotations make the stage unresolvable.
    fn compute_shader_stage(
        &mut self,
        function: &HirFunction,
        def_id: DefId,
        span: Span,
    ) -> Option<MirKernelShaderStage> {
        let stage = shader_stage_for_function(function).or_else(|| self.options.stage_bindings.get(&def_id).copied());
        if stage.is_none() && !annotations_exclusive(function) {
            self.errors.push(MirError::validation(
                span,
                "conflicting shader-stage annotations: at most one of @nucleum, @nucleum fragment, @vertex, or @fragment is allowed",
            ));
        }
        stage
    }

    /// Require a return type before lowering a source callable; missing types abort this function,
    /// not the walk.
    fn lower_function(&mut self, item: &HirItem, function: &HirFunction, body_ctx: &BodyLoweringContext<'_, '_>) {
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
                        !param.is_typus()
                            && matches!(self.types.get_index(*index), IndexExpr::Param(name) if *name == param.name)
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
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; lowered function count is bounded by u32::MAX"
        )]
        let parent_function_id = MirFunctionId(self.functions.len() as u32);
        let device_role = device_role_for_function(function);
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
        } = self.lower_callable_body(
            body_ctx,
            &CallableLoweringConfig { error_ty, parent_function_id, device_role, target, def_id },
        );
        self.errors.extend(errors);
        self.closure_environments.extend(closure_environments);
        self.device_function_metadata
            .extend(device_function_metadata);

        let shader_stage = self.compute_shader_stage(function, def_id, span);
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
                    refused_backends: radix_mir::device::MirRefusedBackends::default(),
                    // The declared tier of the source kernel. The safe switch already lowered it in
                    // analysis, so this is the effective tier the emitters read.
                    tier: radix_hir::kernel_tier_of(annotations, self.interner),
                },
            );
        }
        self.push_function_with_synthetics(
            MirFunction {
                id: parent_function_id,
                source: Some(def_id),
                name: Some(name),
                params,
                locals,
                temps,
                blocks,
                return_ty: MirType::semantic(return_ty),
                error_ty,
                is_async: function.is_async,
                is_generator: function.is_generator,
                shader_stage,
                span,
            },
            synthetics,
        );
    }

    /// Clone shared maps into a body context, then install this analysis's shape, policy, and route
    /// facts.
    fn builder_context(&self, body_ctx: &BodyLoweringContext<'_, 'a>) -> FunctionBuilderContext<'a> {
        let mut context = body_ctx.context_maps.builder_context(
            self.interner,
            body_ctx.empty_textus,
            body_ctx.diagnostics,
            Arc::clone(&body_ctx.struct_fields),
            Arc::clone(&body_ctx.struct_field_types),
            Arc::clone(&body_ctx.function_params),
            Arc::clone(&self.options.imported_function_params),
            Arc::clone(&self.options.cli_parsed_record_fields_by_type),
            Arc::clone(&self.options.cli_record_fields_by_type),
            self.options.cli_adapter_active,
        );
        context.shape_calls = Arc::new(self.unit.shape_obligations.calls.clone());
        context.shape_functions = Arc::new(self.unit.shape_obligations.functions.clone());
        context.call_size_bindings = Arc::new(self.unit.shape_obligations.call_size_bindings.clone());
        context.shape_stores = Arc::new(self.unit.shape_obligations.stores.clone());
        context.proven_indexes = Arc::new(self.unit.shape_obligations.proven_indexes.clone());
        context.function_size_bindings = Arc::new(self.unit.shape_obligations.function_size_bindings.clone());
        context.tensor_edge_policies = Arc::new(self.unit.tensor_edge_policies.clone());
        context.pending_tensor_limes = Arc::clone(&self.pending_tensor_limes);
        context.kernel_lowering = self.options.kernel_lowering;
        context.range_guard_i64_edges = self.options.range_guard_i64_edges == RangeGuardI64Edges::Guard;
        context
    }

    /// Bind parameters before visiting the body: methods prepend a receiver; functions may add CLI
    /// or inherited lanes. A missing body yields no blocks; synthetics and errors are extracted
    /// too.
    fn lower_callable_body(
        &mut self,
        body_ctx: &BodyLoweringContext<'_, '_>,
        config: &CallableLoweringConfig<'_>,
    ) -> CallableLoweringParts {
        let context = self.builder_context(body_ctx);
        let function_shape_relations = context
            .shape_functions
            .get(&config.def_id)
            .cloned()
            .unwrap_or_default();
        let function_size_bindings = context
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
        builder.air_coordinates = self.unit.radix_lanes.lane_for(config.def_id) == Some(radix_semantic::RadixLane::Air);
        builder.function_shape_relations = function_shape_relations;
        builder.formal_parameter_offset = formal_parameter_offset;
        builder.size_params = size_param_names(&callable.type_params);
        let size_type_params = &callable.type_params;
        for binding in function_size_bindings {
            if let Some(parameter) = size_type_params.get(binding.parameter as usize)
                && !parameter.is_typus()
            {
                builder
                    .size_param_sources
                    .insert(parameter.def_id, binding.witness);
            }
        }
        builder.bound_methods = self.bound_method_targets(&callable.type_params);
        let (body, cli_args) = match &config.target {
            CallableLoweringTarget::Function(function) => {
                for param in &function.params {
                    builder.add_param(param.def_id, param.name, param.ty, param.mode, param.span);
                }
                if let Some(body) = function.body.as_ref() {
                    builder.prepare_lane_region(body);
                }
                if function.nucleum_fragment {
                    for (def_id, name, ty, span) in inherited_lane_binding_locals(function, self.unit.resolver) {
                        builder.add_inherited_lane_param(def_id, name, ty, span);
                    }
                }
                (function.body.as_ref(), function.cli_args.as_ref())
            }
            CallableLoweringTarget::Method { struct_item, strukt, method, receiver_ty } => {
                builder.add_param(struct_item.def_id, strukt.name, *receiver_ty, HirParamMode::Owned, method.span);
                for param in &method.func.params {
                    builder.add_param(param.def_id, param.name, param.ty, param.mode, param.span);
                }
                if let Some(body) = method.func.body.as_ref() {
                    builder.prepare_lane_region(body);
                }
                (method.func.body.as_ref(), None)
            }
        };

        let blocks = match body {
            Some(body) => builder.lower_body_with_cli_args(body, cli_args),
            None => Vec::new(),
        };
        let synthetics = builder.take_synthetic_functions();
        let closure_environments = builder.take_closure_environments();
        let device_function_metadata = builder.take_device_function_metadata();
        let lane_domain_local = builder.lane_region.and_then(|region| region.source_local);
        CallableLoweringParts {
            params: builder.params,
            locals: builder.locals,
            temps: builder.temps,
            blocks,
            errors: builder.errors,
            synthetics,
            closure_environments,
            device_function_metadata,
            lane_domain_local,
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
        let vacuum = self.types.primitive(Primitive::Vacuum);
        let numerus = self.types.primitive(Primitive::Numerus);
        let mut entry_return_ty = MirType::semantic(vacuum);
        let context = self.builder_context(body_ctx);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; lowered function count is bounded by u32::MAX"
        )]
        let parent_function_id = MirFunctionId(self.functions.len() as u32);
        let (locals, temps, blocks, errors, synthetics, closure_environments, device_function_metadata) = {
            let mut builder = FunctionBuilder::for_function(self.types, None, context, parent_function_id, None, None);
            builder.shared_bindings = radix_hir::capture::CaptureFacts::for_block(entry).shared;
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
                if let Some(expr) = entry
                    .expr
                    .as_deref()
                    .filter(|expr| expr.ty == Some(numerus))
                {
                    match builder.lower_block_expr(entry, expr) {
                        Some(operand) => {
                            entry_return_ty = MirType::semantic(numerus);
                            builder.terminate_open_current(MirTerminatorKind::Return(Some(operand)), entry.span);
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
            let blocks = builder.finish_blocks();
            let synthetics = builder.take_synthetic_functions();
            let closure_environments = builder.take_closure_environments();
            let device_function_metadata = builder.take_device_function_metadata();
            (
                builder.locals,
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
                shader_stage: None,
                span: entry.span,
            },
            synthetics,
        );
    }
}

/// Collect typed runtime-provided lane locals from immediate body statements in source order.
fn inherited_lane_binding_locals(
    function: &HirFunction,
    resolver: &radix_semantic::Resolver,
) -> Vec<(DefId, Symbol, TypeId, Span)> {
    let Some(body) = function.body.as_ref() else {
        return Vec::new();
    };
    body.statements
        .iter()
        .filter_map(|statement| {
            let HirStatementKind::Local(local) = &statement.kind else {
                return None;
            };
            if !local.runtime_provided {
                return None;
            }
            let symbol = resolver.get_symbol(local.def_id)?;
            (symbol.kind == radix_semantic::SymbolKind::Lane).then_some((
                local.def_id,
                local.name,
                local.ty?,
                statement.span,
            ))
        })
        .collect()
}

/// Device-role and shader-stage assignment share one exclusivity check: at most one compute-entry,
/// composition-fragment, vertex, or fragment annotation may be set.
fn annotations_exclusive(function: &HirFunction) -> bool {
    [
        function.is_kernel,
        function.nucleum_fragment,
        function.is_vertex,
        function.is_fragment,
    ]
    .iter()
    .filter(|&&b| b)
    .count()
        <= 1
}

/// Map HIR function flags to MIR device roles.
///
/// `MirDeviceRole` classifies compute entry (`Kernel`) and the nucleum composition role
/// (`Fragment`). Graphics shader stages (`@ vertex`/ `@ fragment`) set `is_vertex`/`is_fragment` on
/// `HirFunction`, but the shader-stage identity seam is `MirKernelShaderStage`, not
/// `MirDeviceRole`: execution stage and compute helper role are distinct.
fn device_role_for_function(function: &HirFunction) -> Option<MirDeviceRole> {
    if !annotations_exclusive(function) {
        return None;
    }
    if function.is_kernel {
        Some(MirDeviceRole::Kernel)
    } else if function.nucleum_fragment {
        Some(MirDeviceRole::Fragment)
    } else {
        None
    }
}

/// Translate built-in HIR flags to compute, vertex, or fragment stage.
///
/// `None` means no execution-stage flag or conflicting flags. A composition-fragment flag alone has
/// no execution stage. This helper emits no diagnostic and ignores caller stage bindings.
pub fn shader_stage_for_function(function: &HirFunction) -> Option<MirKernelShaderStage> {
    if !annotations_exclusive(function) {
        return None;
    }
    if function.is_kernel {
        Some(MirKernelShaderStage::Compute)
    } else if function.is_vertex {
        Some(MirKernelShaderStage::Vertex)
    } else if function.is_fragment {
        Some(MirKernelShaderStage::Fragment)
    } else {
        None
    }
}

impl MirLowerer<'_> {
    /// `(type parameter, method) → contract method` for one callable's `implet` bounds. The first
    /// bound that declares a method wins, matching the typechecker's lookup order.
    fn bound_method_targets(&self, params: &[HirTypeParam]) -> FxHashMap<(Symbol, Symbol), DefId> {
        let mut targets = FxHashMap::default();
        for param in params {
            let radix_hir::HirTypeParamConstraint::Implet(bounds) = &param.constraint else {
                continue;
            };
            for bound in bounds {
                // An ordering bound targets the contract, possibly imported; instantiation selects
                // the concrete or built-in comparison witness.
                if self.unit.types.ordering_contract == Some(bound.contract)
                    && let Some(compare) = self
                        .unit
                        .interner
                        .lookup(radix_semantic::radix_contract::ORDERING_METHOD)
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

/// Body-visible `magnitudo` parameters, def → name. Value positions carry their compile-time sizes
/// into MIR; `typus` parameters are never values.
fn size_param_names(params: &[HirTypeParam]) -> FxHashMap<DefId, Symbol> {
    params
        .iter()
        .filter(|param| !param.is_typus())
        .map(|param| (param.def_id, param.name))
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

/// As [`index_contains_runtime_extent`], but a symbolic `size` parameter also counts: lowering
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
        IndexExpr::Runtime(_) => true,
        IndexExpr::Param(_) => param_is_runtime,
        IndexExpr::Affine { base, .. } => index_contains_extent(types, *base, param_is_runtime, seen),
        IndexExpr::Divide { numerator, .. } => index_contains_extent(types, *numerator, param_is_runtime, seen),
        IndexExpr::Tuple(dimensions) => dimensions
            .iter()
            .any(|dimension| index_contains_extent(types, *dimension, param_is_runtime, seen)),
        IndexExpr::Literal(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}

/// A HIR definition's local slot and storage type, valid only inside its owning builder.
#[derive(Debug, Clone, Copy)]
pub struct LocalBinding {
    local: MirLocalId,
    ty: MirType,
}

/// Mutable block under construction, addressed by its position in `FunctionBuilder::blocks`.
///
/// A missing terminator means unfinished construction; extraction supplies `Unreachable`. Only
/// validation of the completed program establishes well-formedness.
pub struct OpenBlock {
    id: MirBlockId,
    /// Ordered effects and assignments; append only while the block is open.
    pub statements: Vec<MirStatement>,
    /// `None` while open; `Some` seals the block and determines its outgoing control flow.
    pub terminator: Option<MirTerminator>,
    span: Span,
}

/// Nearest loop/breakable targets and cleanup depth; absent continue target means a non-loop scope.
#[derive(Debug, Clone, Copy)]
struct BreakableContext {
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
    op: radix_hir::HirReductionOp,
    term_ty: MirType,
    accumulator_ty: MirType,
    buckets: Vec<ReductionBucket>,
    coordinates: Vec<MirLocalId>,
    coordinate_ty: MirType,
    group: Option<HirExpression>,
    group_dims: Vec<usize>,
    error_tensor: Option<MirOperand>,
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
    /// so the normal scope-exit release never runs on that edge; the catch block releases these
    /// records (reverse declaration order) before it reads the error.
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
    /// `call ⊥ default` and the dying `⇜` call: the destination is the raw error temp; payloads
    /// store unwrapped.
    RawError,
}

/// Imported namespace/provider identity; package call targets override raw provider routes.
#[derive(Debug, Clone)]
struct ProviderImport {
    kind: MirProviderKind,
    module: Vec<Symbol>,
    item: Symbol,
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

/// One callee parameter, snapshotted out of [`FunctionBuilderContext`]'s `function_params` before
/// call lowering mutably borrows the builder.
#[derive(Clone, Copy)]
struct CallableParamLowerMeta<'a> {
    /// Declared parameter type; `None` for a synthetic receiver slot.
    ty: Option<TypeId>,
    optional: bool,
    default: Option<&'a HirExpression>,
}

/// Semantic maps and runtime symbols read by a function builder.
///
/// Production context comes from `LoweringContextMaps` for the same analyzed module. Arc-backed
/// maps avoid repeating collection per body; source references retain the input lifetime. Nested
/// builders also share the mutex-protected pending tensor-policy callback queue.
pub struct FunctionBuilderContext<'a> {
    interner: Option<&'a Interner>,
    empty_textus: Symbol,
    diagnostic_format_templates: [Symbol; 3],
    diagnostic_separator: Symbol,
    diagnostic_nihil: Symbol,
    /// Lockstep `itera ex` runtime admission message: the fail-closed equal-length guard's panic
    /// textus.
    diagnostic_lockstep_length_mismatch: Symbol,
    /// Failed `numerus ↦ Ordo` payload textus.
    diagnostic_ordo_no_member: Symbol,
    diagnostic_potentia_negative_exponent: Symbol,
    diagnostic_range_step_not_positive: Symbol,
    diagnostic_map_changed_size: Symbol,
    diagnostic_ponde_invalid_index: Symbol,
    diagnostic_accipe_invalid_index: Symbol,
    diagnostic_at_out_of_range: Symbol,
    /// The list `slice` fault payload template.
    diagnostic_slice_out_of_range: Symbol,
    /// The list `take` fault payload template.
    diagnostic_take_out_of_range: Symbol,
    diagnostic_ranged_push_past_maximum: Symbol,
    diagnostic_ranged_remove_below_minimum: Symbol,
    /// A `⇥` kernel exists in the unit: handled blocks emit the device fault-delivery markers.
    fault_delivery: bool,
    function_errors: Arc<FxHashMap<DefId, MirType>>,
    function_async: Arc<FxHashMap<DefId, bool>>,
    function_generator: Arc<FxHashMap<DefId, bool>>,
    function_params: Arc<FxHashMap<DefId, Vec<context::CallableParamMeta<'a>>>>,
    imported_function_params: Arc<FxHashMap<DefId, Vec<ImportedCallableParam>>>,
    tensor_edge_policies: Arc<radix_hir::TensorEdgePolicyTable>,
    pending_tensor_limes: Arc<Mutex<Vec<PendingTensorLimes>>>,
    shape_calls: Arc<FxHashMap<radix_hir::HirId, Vec<ShapeRelation>>>,
    shape_functions: Arc<FxHashMap<DefId, Vec<ShapeRelation>>>,
    call_size_bindings: Arc<FxHashMap<radix_hir::HirId, Vec<RuntimeSizeBinding>>>,
    shape_stores: Arc<FxHashMap<radix_hir::HirId, Vec<ShapeRelation>>>,
    /// Index accesses the checker proved in range: lowered as [`MirProjection::ProvenIndex`].
    /// Absent means checked.
    proven_indexes: Arc<FxHashSet<radix_hir::HirId>>,
    function_size_bindings: Arc<FxHashMap<DefId, Vec<RuntimeSizeBinding>>>,
    structs: Arc<FxHashMap<DefId, Vec<&'a HirField>>>,
    /// Producer-side defaults for imported class fields.
    imported_struct_defaults: Arc<FxHashMap<DefId, Vec<(Symbol, HirExpression)>>>,
    /// Field-name → `MirType` metadata for EVERY struct the analysis knows (local + imported
    /// file-interface structs). Local structs are also in [`Self::structs`]; imported structs exist
    /// only here. Aggregate materialization falls back to this map for zero-init of imported
    /// struct-typed values.
    struct_field_types: Arc<FxHashMap<DefId, FxHashMap<radix_lexer::Symbol, MirType>>>,
    variant_parents: Arc<FxHashMap<DefId, DefId>>,
    /// Enum declaration → ordered variant defs (local + imported file-interface enums). The
    /// no-initializer `varia` zero-init picks the first variant.
    enum_variants: Arc<FxHashMap<DefId, Vec<DefId>>>,
    /// Generic parameter names by struct definition, used to instantiate fields during resource
    /// ownership classification.
    struct_type_params: Arc<FxHashMap<DefId, Vec<Symbol>>>,
    /// (enum declaration, variant name) → variant def for compiler-synthesized arms that resolve
    /// a variant by name (the `capta` boundary's `returned`/`thrown` wraps).
    enum_variant_by_name: Arc<FxHashMap<(DefId, Symbol), DefId>>,
    enum_type_params: Arc<FxHashMap<DefId, Vec<Symbol>>>,
    /// Variant definition to payload names in declaration order; an empty list denotes a unit
    /// variant.
    pub variant_fields: Arc<FxHashMap<DefId, Vec<radix_lexer::Symbol>>>,
    variant_field_tys: Arc<FxHashMap<DefId, FxHashMap<radix_lexer::Symbol, MirType>>>,
    /// Registry conversion rows keyed by ordered pair `(source → destination)`: the coherence
    /// registry's user rows. The failable-call recovery path uses these to re-select the registered
    /// function when a package rewrite dropped the call-site conversion.
    conversion_rows: Arc<FxHashMap<ConversionPair, DefId>>,
    sermo_def: Option<DefId>,
    meus_def: Option<DefId>,
    tuus_def: Option<DefId>,
    scrinium_def: Option<DefId>,
    top_level_consts: Arc<FxHashMap<DefId, &'a HirConst>>,
    /// Static (`generis`) genus fields by `(struct, field)`: a read through the type name inlines
    /// the field's initializer.
    static_fields: Arc<FxHashMap<(DefId, Symbol), &'a HirField>>,
    /// Static (`generis`) fields of imported genus exports by `(struct, field)`: the interface's
    /// folded initializer, inlined by a `module.Tab.Z` read.
    imported_static_fields: Arc<FxHashMap<(DefId, Symbol), HirExpression>>,
    imported_constants: Arc<FxHashMap<(DefId, Symbol), InterfaceConstValue>>,
    provider_imports: Arc<FxHashMap<DefId, ProviderImport>>,
    imported_type_members: Arc<FxHashMap<(DefId, Symbol), MirType>>,
    method_targets: Arc<FxHashMap<(DefId, Symbol), MethodTarget>>,
    creo_hooks: Arc<FxHashMap<DefId, DefId>>,
    interface_implementors: Arc<FxHashMap<DefId, Vec<(DefId, TypeId)>>>,
    imported_method_providers: Arc<FxHashMap<(DefId, Symbol), ImportedMethodProvider>>,
    gpu_builtins: Arc<FxHashMap<DefId, MirKernelBuiltin>>,
    cli_parsed_record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    /// Descriptor-derived CLI record fields keyed by `argumenta` record type; the shared
    /// default-path fallback when the caller supplied no parsed runtime fields for a CLI record
    /// local.
    cli_record_fields_by_type: Arc<FxHashMap<TypeId, Vec<MirRuntimeRecordField>>>,
    /// Build CLI records from temps filled by the caller's adapter before record construction;
    /// compile-time field values are only shape placeholders.
    cli_adapter_active: bool,
    /// How kernels lower for this lowering call (see [`KernelLowering`]).
    kernel_lowering: KernelLowering,
    /// Whether the range-walk increment guard may materialize the default
    /// `numerus` carrier's `i64` edge constants (see
    /// [`MirLoweringOptions::range_guard_i64_edges`]).
    range_guard_i64_edges: bool,
}

impl<'a> FunctionBuilderContext<'a> {
    /// Snapshot optional/default triples before call lowering mutably borrows the builder to
    /// evaluate defaults; borrowed source expressions remain valid for the analysis lifetime.
    fn callable_param_lower_meta(&self, callee: DefId) -> Option<Vec<CallableParamLowerMeta<'a>>> {
        self.function_params.get(&callee).map(|params| {
            params
                .iter()
                .map(|param| CallableParamLowerMeta { ty: param.ty, optional: param.optional, default: param.default })
                .collect()
        })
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
            diagnostic_format_templates: [Symbol(0); 3],
            diagnostic_separator: Symbol(0),
            diagnostic_nihil: Symbol(0),
            diagnostic_lockstep_length_mismatch: Symbol(0),
            diagnostic_ordo_no_member: Symbol(0),
            diagnostic_potentia_negative_exponent: Symbol(0),
            diagnostic_range_step_not_positive: Symbol(0),
            diagnostic_map_changed_size: Symbol(0),
            diagnostic_ponde_invalid_index: Symbol(0),
            diagnostic_accipe_invalid_index: Symbol(0),
            diagnostic_at_out_of_range: Symbol(0),
            diagnostic_slice_out_of_range: Symbol(0),
            diagnostic_take_out_of_range: Symbol(0),
            diagnostic_ranged_push_past_maximum: Symbol(0),
            diagnostic_ranged_remove_below_minimum: Symbol(0),
            fault_delivery: false,
            function_errors: Arc::new(FxHashMap::default()),
            function_async: Arc::new(FxHashMap::default()),
            function_generator: Arc::new(FxHashMap::default()),
            function_params: Arc::new(FxHashMap::default()),
            imported_function_params: Arc::new(FxHashMap::default()),
            tensor_edge_policies: Arc::new(radix_hir::TensorEdgePolicyTable::default()),
            pending_tensor_limes: Arc::new(Mutex::new(Vec::new())),
            shape_calls: Arc::new(FxHashMap::default()),
            shape_functions: Arc::new(FxHashMap::default()),
            call_size_bindings: Arc::new(FxHashMap::default()),
            shape_stores: Arc::new(FxHashMap::default()),
            proven_indexes: Arc::new(FxHashSet::default()),
            function_size_bindings: Arc::new(FxHashMap::default()),
            structs: Arc::new(FxHashMap::default()),
            imported_struct_defaults: Arc::new(FxHashMap::default()),
            struct_field_types: Arc::new(FxHashMap::default()),
            variant_parents: Arc::new(FxHashMap::default()),
            enum_variants: Arc::new(FxHashMap::default()),
            struct_type_params: Arc::new(FxHashMap::default()),
            enum_variant_by_name: Arc::new(FxHashMap::default()),
            enum_type_params: Arc::new(FxHashMap::default()),
            variant_fields: Arc::new(FxHashMap::default()),
            variant_field_tys: Arc::new(FxHashMap::default()),
            conversion_rows: Arc::new(FxHashMap::default()),
            sermo_def: None,
            meus_def: None,
            tuus_def: None,
            scrinium_def: None,
            top_level_consts: Arc::new(FxHashMap::default()),
            static_fields: Arc::new(FxHashMap::default()),
            imported_static_fields: Arc::new(FxHashMap::default()),
            imported_constants: Arc::new(FxHashMap::default()),
            provider_imports: Arc::new(FxHashMap::default()),
            imported_type_members: Arc::new(FxHashMap::default()),
            method_targets: Arc::new(FxHashMap::default()),
            creo_hooks: Arc::new(FxHashMap::default()),
            interface_implementors: Arc::new(FxHashMap::default()),
            imported_method_providers: Arc::new(FxHashMap::default()),
            gpu_builtins: Arc::new(FxHashMap::default()),
            cli_parsed_record_fields_by_type: Arc::new(FxHashMap::default()),
            cli_record_fields_by_type: Arc::new(FxHashMap::default()),
            cli_adapter_active: false,
            kernel_lowering: KernelLowering::Device,
            range_guard_i64_edges: true,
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
/// `FunctionBuilder::element_writebacks`).
pub(crate) struct ElementWriteback {
    receiver: MirOperand,
    index: MirOperand,
    element: MirPlace,
}

/// Mutable storage and control-flow construction for one function.
///
/// Typed HIR and context must agree with `types`. `current == None` means no emission frontier;
/// `switch_to` selects an unfinished block. Emission after sealing records an error. Lowering can
/// leave partial storage/CFG on failure: reject `errors` and validate completed MIR before
/// execution. IDs are dense construction-local slots; never remove or reorder storage/blocks.
pub struct FunctionBuilder<'a> {
    types: &'a TypeTable,
    error_ty: Option<MirType>,
    /// Companion semantic facts and runtime symbols for this body.
    pub context: FunctionBuilderContext<'a>,
    /// Definition-to-local bindings established by successful declaration/parameter lowering.
    pub bindings: FxHashMap<DefId, LocalBinding>,
    /// While lowering `casu A aut B`, every alternative binds the same `DefId`s: payload bindings
    /// reuse the local an earlier alternative made.
    shared_pattern_bindings: bool,
    params: Vec<MirParam>,
    locals: Vec<MirLocalDecl>,
    /// Function-local temporary declarations; append-only allocation uses vector positions as IDs.
    pub temps: Vec<MirTemp>,
    /// Dense block storage; preserve positions while any block ID is in use.
    pub blocks: Vec<OpenBlock>,
    current: Option<MirBlockId>,
    /// The block that received the most recent terminator. A body that ends in `mori` leaves this
    /// as the diverging block even when the block was created before the body began.
    last_terminated: Option<MirBlockId>,
    breakables: Vec<BreakableContext>,
    reduction_fold: Option<ReductionFoldContext>,
    /// Active `reducta via summa … filum` term capture: a valued `redde` inside the captured term
    /// body stores the term value into `term_result` and exits the body — the statements land in
    /// the filum plan entry, not the kernel's inline flow.
    filum_capture: Option<FilumCapture>,
    handlers: Vec<HandlerContext>,
    /// Lexical resource scopes open in this body, innermost last. Blocks push one scope; normal
    /// exits release it, error/return edges leave it for the handler records or run-time frame
    /// teardown.
    resource_scopes: Vec<ResourceScope>,
    /// Per-body memo for owned-resource classification; reused across locals and temporaries.
    resource_type_cache: FxHashMap<TypeId, bool>,
    /// Reusable DFS stack set paired with the resource-type memo.
    resource_type_visiting: FxHashSet<TypeId>,
    /// Handled blocks open now that carry device markers; empty unless the unit declares a `⇥`
    /// kernel.
    device_blocks: Vec<DeviceBlockContext>,
    /// Active `capta` trap boundaries; see [`TrapContext`].
    traps: Vec<TrapContext>,
    /// Monotonic DFS order shared by handler and trap pushes, so `innermost_capture` picks the
    /// lexically innermost boundary.
    capture_depth: usize,
    materializing_consts: FxHashSet<DefId>,
    /// `object!` method receivers lowered inside the call being lowered: `(storage place, asserted
    /// payload temp, storage type)`. A receiver write lands on the payload temp, so a mutating call
    /// stores the payload back into the storage afterwards (`lower_method_call`).
    asserted_receivers: Vec<(MirPlace, MirPlace, MirType)>,
    /// Accumulated construction failures; a nonempty vector disqualifies the body from success.
    pub errors: Vec<MirError>,
    next_value: u32,
    synthetic_functions: Vec<MirFunction>,
    /// Synthesized check helpers keyed by signature: byte-identical helpers are emitted once per
    /// lowering instead of once per call site.
    synthetic_helpers: FxHashMap<SyntheticHelperKey, MirFunctionId>,
    closure_environments: Vec<MirClosureEnvironment>,
    device_function_metadata: MirDeviceFunctionMetadataMap,
    closure_temp_callees: FxHashMap<MirTempId, MirClosureCallee>,
    closure_local_callees: FxHashMap<MirLocalId, MirClosureCallee>,
    captured_bindings: FxHashMap<DefId, MirPlace>,
    captured_binding_metadata: FxHashMap<DefId, (Symbol, MirType)>,
    /// While an assignment target is lowered: the record tensor elements the target's place reaches
    /// through. A record row decodes to a fresh value on every read, so a store into one of its
    /// fields lands in that copy and the store of the whole element back into the tensor finishes
    /// the write. `None` outside an assignment target.
    element_writebacks: Option<Vec<ElementWriteback>>,
    /// `var` locals of this body that closures capture and that are rebound somewhere: their
    /// storage is a shared cell because unmarked closures share the enclosing scope.
    shared_bindings: FxHashSet<DefId>,
    /// In-scope shared bindings → the place holding the cell itself (the declaring local, or a
    /// closure-environment capture slot). Paths read and write the content through
    /// `captured_bindings` (`cell.SharedCell`); nested closures capture the cell from here.
    shared_cells: FxHashMap<DefId, MirPlace>,
    /// Enclosing callable's `magnitudo` parameters, def → name. A body path to one of these defs
    /// lowers to the symbolic size operand, never a runtime local.
    size_params: FxHashMap<DefId, Symbol>,
    /// Enclosing callable's contract-bound methods, keyed by `(type parameter, method)`: the
    /// contract method a `T` receiver call targets until monomorphization picks the witness's own
    /// method.
    bound_methods: FxHashMap<(Symbol, Symbol), DefId>,
    parent_function_id: MirFunctionId,
    device_role: Option<MirDeviceRole>,
    /// AIR's shape-derived coordinate carrier takes precedence over the portable kernel carrier, as
    /// it does during semantic checking.
    air_coordinates: bool,
    /// Execution stage, or `None` for an unstaged body; distinct from device role.
    pub shader_stage: Option<MirKernelShaderStage>,
    /// `copy` parameters: `(param local, owned duplicate local, type, span)`. The body binds the
    /// duplicate; entry emits the deep copy.
    copy_param_entries: Vec<(MirLocalId, MirLocalId, MirType, Span)>,
    function_shape_relations: Vec<ShapeRelation>,
    formal_parameter_offset: u32,
    size_param_sources: FxHashMap<DefId, IndexId>,
    /// The pre-scanned top-level `thread lane` region of a device kernel body.
    lane_region: Option<lane_form::LaneRegion>,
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
            error_ty,
            context,
            bindings: FxHashMap::default(),
            shared_pattern_bindings: false,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: Vec::new(),
            current: None,
            last_terminated: None,
            breakables: Vec::new(),
            reduction_fold: None,
            filum_capture: None,
            handlers: Vec::new(),
            resource_scopes: Vec::new(),
            resource_type_cache: FxHashMap::default(),
            resource_type_visiting: FxHashSet::default(),
            device_blocks: Vec::new(),
            traps: Vec::new(),
            capture_depth: 0,
            materializing_consts: FxHashSet::default(),
            asserted_receivers: Vec::new(),
            errors: Vec::new(),
            next_value: 0,
            synthetic_functions: Vec::new(),
            synthetic_helpers: FxHashMap::default(),
            closure_environments: Vec::new(),
            device_function_metadata: MirDeviceFunctionMetadataMap::default(),
            closure_temp_callees: FxHashMap::default(),
            closure_local_callees: FxHashMap::default(),
            captured_bindings: FxHashMap::default(),
            captured_binding_metadata: FxHashMap::default(),
            element_writebacks: None,
            shared_bindings: FxHashSet::default(),
            shared_cells: FxHashMap::default(),
            size_params: FxHashMap::default(),
            bound_methods: FxHashMap::default(),
            parent_function_id,
            device_role,
            air_coordinates: false,
            shader_stage,
            copy_param_entries: Vec::new(),
            function_shape_relations: Vec::new(),
            formal_parameter_offset: 0,
            size_param_sources: FxHashMap::default(),
            lane_region: None,
        }
    }

    /// Whether this body lowers in the device-translatable form: it is a device function and the
    /// route does not ask for host kernel lowering.
    fn is_device_lowering(&self) -> bool {
        self.device_role.is_some() && self.context.kernel_lowering == KernelLowering::Device
    }

    /// Whether the route lowers kernels as ordinary host functions. Unlike
    /// [`Self::is_device_lowering`], this holds for every body of the lowering call, kernel or not.
    fn is_host_kernel_lowering(&self) -> bool {
        self.context.kernel_lowering == KernelLowering::Host
    }

    /// The run-time witness recorded for a body-visible `size` parameter: the tensor argument axis
    /// that carries its value (`fn decode<size N>( tensor<f32, [N]> proto, ..)` records `proto`'s
    /// first axis). `None` means the parameter has no value at the use site.
    fn size_param_source(&self, symbol: Symbol) -> Option<IndexId> {
        let def_id = self
            .size_params
            .iter()
            .find_map(|(def_id, name)| (*name == symbol).then_some(*def_id))?;
        self.size_param_sources.get(&def_id).copied()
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
            IndexExpr::Runtime(_) => true,
            IndexExpr::Affine { base, .. } => {
                self.body_index_contains_runtime_extent(*base, seen, witnessed_size_params)
            }
            IndexExpr::Divide { numerator, .. } => {
                self.body_index_contains_runtime_extent(*numerator, seen, witnessed_size_params)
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
        let handler_depth = self.handlers.last().map_or(0, |handler| handler.depth);
        let trap = self.traps.last_mut()?;
        if trap.depth <= handler_depth {
            return None;
        }
        let snapshot = trap.clone();
        trap.error_paths = true;
        Some(snapshot)
    }

    /// Append a parameter and its local slot in ABI order, binding `def_id` for body reads.
    ///
    /// `ty` and `name` belong to the supplied arenas. Access intent becomes `MirParamMode`; the
    /// local stores the referent type. Copy-view parameters bind a duplicate filled at body entry.
    /// This requires no current block; callers must supply unique definitions and valid signature
    /// types.
    pub fn add_param(&mut self, def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, mode: HirParamMode, span: Span) {
        let local = self.next_local_id();
        // MIR access intent lives in parameter modes, not slot types. Peel the access wrapper so
        // calls and projections operate on payload storage.
        let (copy_param, storage_ty) = match self.normalized_type(ty) {
            Type::Ref(mutability, inner) => (*mutability == SemanticMutability::Copy, *inner),
            _ => (false, ty),
        };
        let mir_ty = MirType::semantic(storage_ty);
        // Keep `in` mutable and `MutRef`: scalar borrow frames must not treat it as an owned value.
        let (mir_mode, mutable) = match mode {
            HirParamMode::Owned | HirParamMode::Axis => (MirParamMode::Owned, false),
            HirParamMode::De => (MirParamMode::Ref, false),
            HirParamMode::In => (MirParamMode::MutRef, true),
            HirParamMode::Ex => (MirParamMode::Move, false),
        };
        self.params
            .push(MirParam { local, name: Some(name), ty: mir_ty, mode: mir_mode, span });
        self.locals
            .push(MirLocalDecl { id: local, name: Some(name), ty: mir_ty, mutable, span });
        if copy_param {
            // `copy`: the callee receives a fresh owned duplicate at entry; the caller's value is
            // never shared with the body.
            let duplicate = self.next_local_id();
            self.locals
                .push(MirLocalDecl { id: duplicate, name: Some(name), ty: mir_ty, mutable: true, span });
            self.copy_param_entries
                .push((local, duplicate, mir_ty, span));
            self.bindings
                .insert(def_id, LocalBinding { local: duplicate, ty: mir_ty });
            return;
        }
        self.bindings
            .insert(def_id, LocalBinding { local, ty: mir_ty });
    }

    /// Emit the entry deep copy for every `copy` parameter.
    fn emit_copy_param_entries(&mut self) {
        for (param, duplicate, ty, span) in std::mem::take(&mut self.copy_param_entries) {
            self.runtime_call_to_place(
                Some(MirPlace::local(duplicate)),
                MirIntrinsic::Duplicate,
                vec![MirOperand::Place(MirPlace::local(param))],
                ty,
                span,
            );
        }
    }

    /// Bind a declared lane as a lane-mode parameter, preserving its declared type.
    fn add_lane_param(&mut self, def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, span: Span) {
        self.add_lane_param_with_mode(def_id, name, ty, span, MirParamMode::Lane);
    }

    /// Bind a fragment's runtime lane with the distinct inherited-lane ABI mode.
    fn add_inherited_lane_param(&mut self, def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, span: Span) {
        self.add_lane_param_with_mode(def_id, name, ty, span, MirParamMode::LaneInherited);
    }

    /// Allocate immutable lane storage and retain the ABI distinction between declared and
    /// inherited lanes.
    fn add_lane_param_with_mode(
        &mut self,
        def_id: DefId,
        name: radix_lexer::Symbol,
        ty: TypeId,
        span: Span,
        mode: MirParamMode,
    ) {
        let local = self.next_local_id();
        let mir_ty = MirType::semantic(ty);
        self.params
            .push(MirParam { local, name: Some(name), ty: mir_ty, mode, span });
        self.locals
            .push(MirLocalDecl { id: local, name: Some(name), ty: mir_ty, mutable: false, span });
        self.bindings
            .insert(def_id, LocalBinding { local, ty: mir_ty });
    }

    /// Allocate an unnamed local with a default span and bind a HIR definition for direct tests.
    ///
    /// Returns its function-local ID without emitting an initializer. `ty` must resolve in this
    /// builder's arena; a repeated definition replaces the map entry, not the earlier declaration.
    pub fn add_test_binding(&mut self, def_id: DefId, ty: MirType, mutable: bool) -> MirLocalId {
        let local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: local, name: None, ty, mutable, span: Span::default() });
        self.bindings.insert(def_id, LocalBinding { local, ty });
        local
    }

    /// Ordinary callable body path without descriptor-backed CLI arguments.
    fn lower_body(&mut self, body: &HirBlock) -> Vec<MirBlock> {
        self.lower_body_with_cli_args(body, None)
    }

    /// Emit entry shape checks, copy-parameter duplicates, CLI records, and referenced constants
    /// before body control flow. Add a fall-through return only if the frontier remains open, then
    /// drain blocks.
    fn lower_body_with_cli_args(&mut self, body: &HirBlock, cli_args: Option<&radix_hir::HirParam>) -> Vec<MirBlock> {
        self.shared_bindings = radix_hir::capture::CaptureFacts::for_block(body).shared;
        let entry = self.fresh_block(body.span);
        self.switch_to(entry);
        // `None` means the check already recorded its diagnostic in `self.errors`.
        self.emit_function_entry_shape_check(body.span);
        self.emit_copy_param_entries();
        if let Some(cli_args) = cli_args {
            self.add_runtime_record_local(cli_args);
        }
        self.materialize_referenced_top_level_consts(body);
        self.visit_block(body);
        self.terminate_open_current(MirTerminatorKind::Return(None), body.span);
        self.finish_blocks()
    }

    /// Initialize referenced constants before branches/loops: a skipped first-use path must not
    /// leave cached locals unassigned.
    fn materialize_referenced_top_level_consts(&mut self, body: &HirBlock) {
        let mut collector = TopLevelConstCollector {
            top_level_consts: &self.context.top_level_consts,
            found: Vec::new(),
            seen: FxHashSet::default(),
        };
        collector.visit_block(body);

        for def_id in collector.found {
            let Some(konst) = self.context.top_level_consts.get(&def_id).copied() else {
                continue;
            };
            self.lower_top_level_const_binding(def_id, konst, body.span);
        }
    }

    /// CLI argument records are synthesized locals, not ABI parameters; reject non-record metadata.
    fn add_runtime_record_local(&mut self, param: &radix_hir::HirParam) {
        let mir_ty = MirType::semantic(param.ty);
        let id = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id, name: Some(param.name), ty: mir_ty, mutable: true, span: param.span });
        if matches!(self.types.get(param.ty), Type::Record(_)) {
            self.lower_cli_record_initializer(id, param.ty, mir_ty, param.span);
        } else {
            self.errors
                .push(MirError::unsupported(param.span, "non-record CLI argument binding"));
        }
        self.bindings
            .insert(param.def_id, LocalBinding { local: id, ty: mir_ty });
    }

    /// Allocate field temps in record iteration order; the external CLI adapter must fill them
    /// before use.
    fn runtime_adapter_record_fields(&mut self, record_ty: TypeId, span: Span) -> Vec<MirNamedOperand> {
        let fields = match self.types.get(record_ty) {
            Type::Record(fields) => fields.clone(),
            _ => return Vec::new(),
        };
        fields
            .into_iter()
            .map(|(name, field_ty)| {
                let ty = MirType::semantic(field_ty);
                let temp = self.push_temp(ty, span);
                MirNamedOperand { name, value: MirOperand::Temp(temp) }
            })
            .collect()
    }

    /// Materialize array/row recipes in field order; scalar operands need no extra construct.
    fn runtime_record_fields(&mut self, fields: Vec<MirRuntimeRecordField>, span: Span) -> Vec<MirNamedOperand> {
        fields
            .into_iter()
            .map(|field| {
                let value = match field.value {
                    MirRuntimeRecordValue::Operand(value) => value,
                    MirRuntimeRecordValue::Array { ty, items } => self.construct_temp(
                        MirAggregateKind::Array,
                        MirAggregateFields::Ordered(items.into_iter().map(MirAggregateItem::Operand).collect()),
                        ty,
                        span,
                    ),
                    MirRuntimeRecordValue::Rows { ty, rows } => {
                        let row_ty = match self.types.get(ty.semantic_id()) {
                            Type::Array(element) => MirType::semantic(*element),
                            _ => ty,
                        };
                        let items = rows
                            .into_iter()
                            .map(|row| {
                                let items = row.into_iter().map(MirAggregateItem::Operand).collect();
                                MirAggregateItem::Operand(self.construct_temp(
                                    MirAggregateKind::Array,
                                    MirAggregateFields::Ordered(items),
                                    row_ty,
                                    span,
                                ))
                            })
                            .collect();
                        self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(items), ty, span)
                    }
                };
                MirNamedOperand { name: field.name, value }
            })
            .collect()
    }

    /// Descriptor-derived CLI record fields for a record type (shared default-path fallback).
    /// Returns an empty surface for non-CLI record locals, matching the pre-fallback behavior.
    fn cli_record_fields_for_type(&mut self, ty: TypeId, span: Span) -> Vec<MirNamedOperand> {
        let Some(fields) = self.context.cli_record_fields_by_type.get(&ty).cloned() else {
            return Vec::new();
        };
        self.runtime_record_fields(fields, span)
    }

    /// CLI record sources, in priority order: adapter temps, parsed runtime fields, descriptor
    /// defaults.
    fn lower_cli_record_initializer(&mut self, id: MirLocalId, ty: TypeId, mir_ty: MirType, span: Span) {
        let fields = if self.context.cli_adapter_active {
            // The record reads runtime-filled temps; the emitted adapter seeds them from the typed
            // value table.
            self.runtime_adapter_record_fields(ty, span)
        } else if let Some(fields) = self
            .context
            .cli_parsed_record_fields_by_type
            .get(&ty)
            .cloned()
        {
            self.runtime_record_fields(fields, span)
        } else {
            self.cli_record_fields_for_type(ty, span)
        };
        let value = self.construct_temp(MirAggregateKind::Record, MirAggregateFields::Named(fields), mir_ty, span);
        self.assign(MirPlace::local(id), value, mir_ty, span);
    }

    /// Bind only the synthesized first raw-argv local through the process provider; device locals
    /// stay runtime-owned.
    fn lower_raw_entry_args(&mut self, entry: &HirBlock, args_name: Option<Symbol>) {
        let Some(statement) = entry.statements.first() else {
            return;
        };
        let HirStatementKind::Local(local) = &statement.kind else {
            return;
        };
        if !local.runtime_provided || Some(local.name) != args_name {
            return;
        }
        let Some(ty) = local.ty else {
            return;
        };
        if !matches!(self.types.get(ty), Type::Array(element) if *element == self.types.primitive(Primitive::Textus)) {
            return;
        }
        if self.lower_local(local, statement.span).is_none() {
            return;
        }
        let binding = self.bindings[&local.def_id];
        let Some((module, name)) = self
            .context
            .interner
            .and_then(|interner| Some((interner.lookup("processus")?, interner.lookup("argv")?)))
        else {
            self.errors
                .push(MirError::unsupported(statement.span, "raw entry args provider identity"));
            return;
        };
        self.runtime_call_to_place(
            Some(MirPlace::local(binding.local)),
            MirIntrinsic::Provider(MirProvider {
                kind: MirProviderKind::Kernel(radix_mir::KernelModule::Processus),
                module: vec![module],
                name,
            }),
            Vec::new(),
            binding.ty,
            statement.span,
        );
    }

    /// Allocate and initialize a typed HIR local at the current frontier.
    ///
    /// Runtime-provided locals already bound here are reused. Mutable locals without initializers
    /// use type-shaped zero; immutable deferred bindings stay unassigned. Captured/rebound locals
    /// may use shared cells. The caller owns resource-scope registration.
    ///
    /// # Errors
    /// Returns `None` on missing facts or failed lowering; errors and partial storage may remain.
    /// `Some(())` means the definition is bound, not that all accumulated errors are clear.
    pub fn lower_local(&mut self, local: &HirLocal, span: Span) -> Option<()> {
        if local.runtime_provided && self.bindings.contains_key(&local.def_id) {
            return Some(());
        }

        let Some(ty) = local.ty else {
            self.errors
                .push(MirError::missing_type(span, "local declaration"));
            return None;
        };

        // Local slots store access-marker payloads so projections and method receivers see values,
        // not wrappers.
        let copy_bind = self.types.is_copy_view(ty);
        // A `ref` local reads a place: its storage type is the payload too.
        let mir_ty = if copy_bind || self.types.is_own_view(ty) || self.types.is_ref_view(ty) {
            MirType::semantic(self.types.peel_access_marker(ty).1)
        } else {
            MirType::semantic(ty)
        };
        let id = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id, name: Some(local.name), ty: mir_ty, mutable: local.mutable, span });

        if local.mutable && self.shared_bindings.contains(&local.def_id) {
            return self.lower_shared_local(local, id, ty, mir_ty, span);
        }

        if let Some(init) = &local.init {
            if let HirExpressionKind::ConversioAssign { source, recovery, .. } = &init.kind {
                // The conversion target is this new binding, not a resolvable self-reference;
                // convert into its slot.
                self.lower_conversio_assign_to_destination(
                    source,
                    recovery.as_deref(),
                    MirPlace::local(id),
                    mir_ty,
                    span,
                    init,
                )?;
            } else if let Some(site) = &local.await_store {
                self.lower_await_store(init, MirPlace::local(id), mir_ty, site.clone(), span)?;
            } else if local.size_decl && !local.size_static {
                // A runtime `const size` is a lift store: evaluate its source once, check the
                // scalar witness for non-negativity, then store.
                let value = self.lower_expr_value(init)?;
                self.runtime_call_to_place(
                    None,
                    MirIntrinsic::TensorShapeCheck(MirShapeCheck {
                        relations: Vec::new(),
                        size_bindings: vec![MirShapeBinding {
                            parameter: 0,
                            witness: MirShapeExpr::ScalarArgument { argument: 0 },
                        }],
                    }),
                    vec![value.clone()],
                    MirType::semantic(self.types.primitive(Primitive::Vacuum)),
                    span,
                );
                self.assign(MirPlace::local(id), value, mir_ty, span);
            } else if self.context.shape_stores.contains_key(&init.id)
                && !matches!(init.kind, HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..))
            {
                let value = self.lower_expr_value(init)?;
                self.emit_store_shape_check(init.id, value.clone(), span)?;
                self.assign(MirPlace::local(id), value, mir_ty, span);
            } else if copy_bind {
                // `copy` bind: deep-duplicate the initializer; the source stays live and shares
                // nothing with the binding.
                let source = self.lower_expr_value(init)?;
                self.runtime_call_to_place(
                    Some(MirPlace::local(id)),
                    MirIntrinsic::Duplicate,
                    vec![source],
                    mir_ty,
                    span,
                );
            } else {
                self.lower_expr_to_destination(init, MirPlace::local(id), mir_ty)?;
            }
        } else if local.runtime_provided && matches!(self.types.get(ty), Type::Record(_)) {
            self.lower_cli_record_initializer(id, ty, mir_ty, span);
        } else if local.runtime_provided {
            // Runtime-provided vertex shader locals (position, out_position) are bound by the
            // runtime, not by an initializer or zero-init.
        } else if local.mutable {
            let zero = self.type_zero_operand(ty, span)?;
            self.assign(MirPlace::local(id), zero, mir_ty, span);
        }
        // `fixum`/`sit` deferred-init (`!mutable`, no init`) stays unassigned until `←`.
        self.bindings
            .insert(local.def_id, LocalBinding { local: id, ty: mir_ty });
        Some(())
    }

    /// Stage the initializer/zero, then construct a fresh shared cell each time the declaration
    /// runs. Body paths access the payload projection; nested closures capture the cell, preserving
    /// rebinding.
    fn lower_shared_local(
        &mut self,
        local: &HirLocal,
        id: MirLocalId,
        ty: TypeId,
        mir_ty: MirType,
        span: Span,
    ) -> Option<()> {
        let staging = self.push_temp(mir_ty, span);
        let staging_place = MirPlace::temp(staging);
        if let Some(init) = &local.init {
            if let HirExpressionKind::ConversioAssign { source, recovery, .. } = &init.kind {
                self.lower_conversio_assign_to_destination(
                    source,
                    recovery.as_deref(),
                    staging_place.clone(),
                    mir_ty,
                    span,
                    init,
                )?;
            } else if let Some(site) = &local.await_store {
                self.lower_await_store(init, staging_place.clone(), mir_ty, site.clone(), span)?;
            } else {
                self.lower_expr_to_destination(init, staging_place.clone(), mir_ty)?;
            }
        } else {
            let zero = self.type_zero_operand(ty, span)?;
            self.assign(staging_place.clone(), zero, mir_ty, span);
        }
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(id),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::SharedCell,
                    ty: mir_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(MirOperand::Place(
                        staging_place,
                    ))]),
                },
            },
            span,
        });
        let cell = MirPlace::local(id);
        let mut content = cell.clone();
        content.projections.push(MirProjection::SharedCell);
        self.captured_bindings.insert(local.def_id, content);
        self.captured_binding_metadata
            .insert(local.def_id, (local.name, mir_ty));
        self.shared_cells.insert(local.def_id, cell);
        self.bindings
            .insert(local.def_id, LocalBinding { local: id, ty: mir_ty });
        Some(())
    }

    /// Materialize a typed constant into an immutable local at the current frontier.
    ///
    /// `item_def_id` is the source binding identity. Unlike the cached top-level path, this always
    /// allocates, so callers must avoid duplicate materialization.
    ///
    /// # Errors
    /// Returns `None` on missing type or initializer failure, leaving the definition unbound;
    /// partial MIR and diagnostics may remain.
    pub fn lower_const_binding(&mut self, item_def_id: DefId, konst: &HirConst, span: Span) -> Option<()> {
        let Some(ty) = konst.ty else {
            self.errors
                .push(MirError::missing_type(span, "top-level const declaration"));
            return None;
        };

        let mir_ty = MirType::semantic(ty);
        let id = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id, name: Some(konst.name), ty: mir_ty, mutable: false, span });
        if let HirExpressionKind::ConversioAssign { source, recovery, .. } = &konst.value.kind {
            // Typed `↤` initializer: the destination is the const binding just declared, so convert
            // the source to its declared type and store once.
            self.lower_conversio_assign_to_destination(
                source,
                recovery.as_deref(),
                MirPlace::local(id),
                mir_ty,
                span,
                &konst.value,
            )?;
        } else {
            self.lower_expr_to_destination(&konst.value, MirPlace::local(id), mir_ty)?;
        }
        self.bindings
            .insert(item_def_id, LocalBinding { local: id, ty: mir_ty });
        Some(())
    }

    /// Reuse cached constant locals; reject recursive materialization before publishing a new
    /// binding.
    fn lower_top_level_const_binding(
        &mut self,
        item_def_id: DefId,
        konst: &HirConst,
        span: Span,
    ) -> Option<LocalBinding> {
        if let Some(binding) = self.bindings.get(&item_def_id).copied() {
            return Some(binding);
        }
        if !self.materializing_consts.insert(item_def_id) {
            self.errors
                .push(MirError::unsupported(span, "recursive top-level const before MIR lowering"));
            return None;
        }

        let Some(ty) = konst.ty else {
            self.errors
                .push(MirError::missing_type(span, "top-level const declaration"));
            self.materializing_consts.remove(&item_def_id);
            return None;
        };

        let mir_ty = MirType::semantic(ty);
        let id = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id, name: Some(konst.name), ty: mir_ty, mutable: false, span });
        let lowered = self.lower_expr_to_destination(&konst.value, MirPlace::local(id), mir_ty);
        self.materializing_consts.remove(&item_def_id);
        lowered?;
        let binding = LocalBinding { local: id, ty: mir_ty };
        self.bindings.insert(item_def_id, binding);
        Some(binding)
    }

    /// Lower assignment, or delegate a non-assignment expression to ordinary expression lowering.
    ///
    /// Requires typed operands and an open frontier. Ordinary stores return the destination place;
    /// host tensor bracket stores return their runtime-call result. Target projection precedes RHS
    /// lowering; decoded tensor-record elements are written back after the store.
    ///
    /// # Errors
    /// `None` means lowering could not produce an operand; inspect `errors` and the changed CFG.
    pub fn lower_assignment_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::Assign(lhs, rhs) = &expr.kind else {
            return self.lower_expr_value(expr);
        };

        if let Some(result) = self.lower_tensor_bracket_set(lhs, rhs, expr.span) {
            return Some(result);
        }
        if let Some(result) = self.lower_union_field_assign(lhs, rhs, expr.span) {
            return result;
        }

        let fallback_ty = self.expr_ty(rhs)?;
        let (place, ty, writebacks) = self.lower_assignment_place_writeback(lhs, fallback_ty)?;
        self.lower_expr_to_destination(rhs, place.clone(), ty)?;
        self.flush_element_writebacks(writebacks, expr.span);
        Some(MirOperand::Place(place))
    }

    /// Lower `target ↤ source` through the ordinary conversion owner, not a parallel
    /// implementation. Evaluate target projections once, then source/conversion, store once, and
    /// flush element writebacks. Returns the stored place; conversion-check tests in `radix-module`
    /// pin equivalence with explicit `↦`.
    fn lower_conversio_assign_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::ConversioAssign { target, source, recovery, .. } = &expr.kind else {
            return self.lower_expr_value(expr);
        };
        let fallback_ty = self.expr_ty(source)?;
        let (place, ty, writebacks) = self.lower_assignment_place_writeback(target, fallback_ty)?;
        self.lower_conversio_assign_to_destination(source, recovery.as_deref(), place.clone(), ty, expr.span, expr)?;
        self.flush_element_writebacks(writebacks, expr.span);
        Some(MirOperand::Place(place))
    }

    /// Convert directly into a newly declared binding: its HIR target is a declaration, not a
    /// readable self-reference. Preserve conversion hints and failure-only recovery through
    /// `lower_conversio`.
    fn lower_conversio_assign_to_destination(
        &mut self,
        source: &HirExpression,
        recovery: Option<&HirExpression>,
        destination: MirPlace,
        ty: MirType,
        span: Span,
        expr: &HirExpression,
    ) -> Option<()> {
        // `a ↤ x via R`: `expr` is the `↤` node, so the `via` hint travels exactly as the explicit
        // `x ↦ T via R` conversion's params.
        let params: &[Symbol] = match &expr.kind {
            HirExpressionKind::ConversioAssign { params, .. } => params,
            _ => &[],
        };
        let converted = self.lower_conversio(source, ty.semantic_id(), params, recovery, None, expr)?;
        self.assign(destination, converted, ty, span);
        Some(())
    }

    /// Host coordinate tensor stores use `TensorSet`; `None` also means this special path did not
    /// apply.
    fn lower_tensor_bracket_set(&mut self, lhs: &HirExpression, rhs: &HirExpression, span: Span) -> Option<MirOperand> {
        if self.is_device_lowering() {
            return None;
        }
        let HirExpressionKind::Index(object, index) = &lhs.kind else {
            return None;
        };
        if !object
            .ty
            .is_some_and(|ty| radix_semantic::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty))
        {
            return None;
        }

        let receiver = self.lower_expr_value(object)?;
        let index = self.lower_tensor_index_list_operand(index)?;
        let value = self.lower_expr_value(rhs)?;
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![receiver, index, value],
            vacuum,
            span,
        ))
    }

    /// Resolve the target once, apply the integer slot's store policy, then flush decoded-element
    /// writebacks.
    fn lower_inc_dec_stmt(&mut self, span: Span, inc_dec: &radix_hir::HirIncDec) {
        let Some(fallback_ty) = self.expr_ty(&inc_dec.target) else {
            return;
        };
        let Some((place, ty, writebacks)) = self.lower_assignment_place_writeback(&inc_dec.target, fallback_ty) else {
            return;
        };
        let bin_op = match inc_dec.op {
            radix_hir::HirIncDecOp::Inc => MirBinOp::Add,
            radix_hir::HirIncDecOp::Dec => MirBinOp::Sub,
        };
        let lhs = MirOperand::Place(place.clone());
        let rhs = MirOperand::Constant(MirConstant::Int(1));
        let value = self.assign_temp(MirValueKind::Binary { op: bin_op, lhs, rhs }, ty, span);
        // `place ↑` is a store: the exact successor lands in the slot under the slot's policy, and
        // a failure has the store identity.
        let value = if !self.is_device_lowering() && self.is_integer_store_slot(ty) {
            let slot = match &inc_dec.target.kind {
                HirExpressionKind::Path(_) | HirExpressionKind::Field(..) => place
                    .projections
                    .iter()
                    .rev()
                    .find_map(|projection| match projection {
                        MirProjection::Field(name) => Some(*name),
                        _ => None,
                    })
                    .or_else(|| match place.base {
                        MirPlaceBase::Local(id) => self
                            .locals
                            .iter()
                            .find(|local| local.id == id)
                            .and_then(|local| local.name),
                        MirPlaceBase::Temp(_) => None,
                    }),
                _ => None,
            };
            let site = radix_hir::HirStoreSite {
                kind: radix_hir::HirStoreKind::Assignment,
                slot,
                inferred_from: None,
                inferred_text: None,
            };
            self.integer_store_convert(value, ty, site, span)
        } else {
            value
        };
        self.assign(place, value, ty, span);
        self.flush_element_writebacks(writebacks, span);
    }

    /// Whether `ty` is an integer slot whose policy a store applies: a trapping `numerus`, a
    /// `wrapping` or a `saturating` word.
    pub(super) fn is_integer_store_slot(&self, ty: MirType) -> bool {
        match self.normalized_type(self.types.peel_access_marker(ty.semantic_id()).1) {
            // Every integer slot takes the node: at the cap the exact successor (`i64::MAX + 1`) is
            // a value the carrier holds, so only the store check keeps it out of an `i64` slot.
            Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::Primitive(Primitive::Numerus) => true,
            // Deliberate: a store into `inf` is total (nothing to fit), so it takes no store node;
            // `integer_range()` is `None` for `inf`.
            Type::SizedNumeric(Primitive::Numerus, width) => width.integer_range().is_some(),
            _ => false,
        }
    }

    /// A checked `Convert` of an integer value into its own slot type: the store node for a
    /// position whose HIR carries no `Conversio` (`x ↑`).
    fn integer_store_convert(
        &mut self,
        value: MirOperand,
        slot_ty: MirType,
        site: radix_hir::HirStoreSite,
        span: Span,
    ) -> MirOperand {
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: Some(site),
                flavor: MirConversionFlavor::Runtime,
                source_ty: slot_ty,
                target_ty: slot_ty,
                params: Vec::new(),
                recovery: None,
                struct_defaults: Vec::new(),
            }),
            vec![value],
            slot_ty,
            span,
        )
    }

    /// Reject decoded tensor-record targets when the caller cannot flush writebacks; otherwise
    /// stores would mutate only a copy.
    fn lower_assignment_place_with_fallback(
        &mut self,
        expr: &HirExpression,
        fallback_ty: MirType,
    ) -> Option<(MirPlace, MirType)> {
        let (place, ty, writebacks) = self.lower_assignment_place_writeback(expr, fallback_ty)?;
        if !writebacks.is_empty() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "in-place mutation through a record tensor element is not lowered; assign the field or the whole element",
            ));
            return None;
        }
        Some((place, ty))
    }

    /// The place an assignment to `expr` writes, with the record tensor elements it reaches
    /// through: the caller stores the written place and then calls
    /// [`Self::flush_element_writebacks`].
    fn lower_assignment_place_writeback(
        &mut self,
        expr: &HirExpression,
        fallback_ty: MirType,
    ) -> Option<(MirPlace, MirType, Vec<ElementWriteback>)> {
        let outer = self.element_writebacks.replace(Vec::new());
        let result = self.lower_assignment_place_inner(expr, fallback_ty);
        let writebacks = std::mem::replace(&mut self.element_writebacks, outer).unwrap_or_default();
        result.map(|(place, ty)| (place, ty, writebacks))
    }

    /// Store decoded elements back after field mutation, innermost first so nested updates reach
    /// their containing element before it is written back.
    fn flush_element_writebacks(&mut self, writebacks: Vec<ElementWriteback>, span: Span) {
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        for writeback in writebacks.into_iter().rev() {
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    writeback.receiver,
                    writeback.index,
                    MirOperand::Place(writeback.element),
                ],
                vacuum,
                span,
            );
        }
    }

    /// Resolve local/captured storage or projections; only field/index results may use the fallback
    /// type.
    fn lower_assignment_place_inner(
        &mut self,
        expr: &HirExpression,
        fallback_ty: MirType,
    ) -> Option<(MirPlace, MirType)> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                if let Some(place) = self.captured_bindings.get(def_id).cloned() {
                    let Some((_, ty)) = self.captured_binding_metadata.get(def_id).copied() else {
                        self.errors.push(MirError::unsupported(
                            expr.span,
                            "assignment target capture is missing metadata",
                        ));
                        return None;
                    };
                    return Some((place, ty));
                }
                let Some(binding) = self.bindings.get(def_id).copied() else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "assignment target that does not resolve to a local",
                    ));
                    return None;
                };

                Some((MirPlace::local(binding.local), binding.ty))
            }
            HirExpressionKind::Field(object, name) => {
                // Use projectable-place lowering so narrowed optional bases unwrap before field
                // projection.
                let mut place = self.lower_projectable_place(object)?;
                place.projections.push(MirProjection::Field(*name));
                let ty = expr.ty.map_or(fallback_ty, MirType::semantic);
                Some((place, ty))
            }
            HirExpressionKind::Index(object, index) => {
                let mut place = self.lower_projectable_place(object)?;
                let projection = self.lower_index_projection(&place, object.ty, index, expr.id)?;
                place.projections.push(projection);
                let ty = expr.ty.map_or(fallback_ty, MirType::semantic);
                Some((place, ty))
            }
            _ => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "assignment target that is not an addressable place",
                ));
                None
            }
        }
    }

    /// Give constants/block-local value IDs typed storage before transferring them across a return
    /// edge.
    fn lower_transfer_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let operand = self.lower_expr_value(expr)?;
        match operand {
            MirOperand::Constant(_) | MirOperand::Value(_) => {
                let ty = self.expr_ty(expr)?;
                Some(self.assign_temp(MirValueKind::Operand(operand), ty, expr.span))
            }
            MirOperand::Place(_) | MirOperand::Temp(_) => Some(operand),
        }
    }

    /// Use the common typed-storage transfer path for normal returns.
    fn lower_return_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_transfer_expr(expr)
    }

    /// Resolve captures/locals before variants, cached constants, size witnesses, and function
    /// values.
    fn lower_path(&mut self, def_id: DefId, expr: &HirExpression) -> Option<MirOperand> {
        if let Some(place) = self.captured_bindings.get(&def_id).cloned() {
            let storage_ty = self
                .captured_binding_metadata
                .get(&def_id)
                .map(|(_, ty)| *ty);
            let place = self.adapt_narrowed_place(place, storage_ty, expr);
            return Some(MirOperand::Place(place));
        }
        let Some(binding) = self.bindings.get(&def_id).copied() else {
            if self.context.variant_parents.contains_key(&def_id) {
                let Some(field_names) = self.context.variant_fields.get(&def_id) else {
                    self.errors
                        .push(MirError::unsupported(expr.span, "enum variant path is missing field metadata"));
                    return None;
                };
                if !field_names.is_empty() {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "payload enum variant path without constructor call",
                    ));
                    return None;
                }
                let ty = self.variant_value_ty(expr)?;
                return Some(self.construct_temp(
                    MirAggregateKind::EnumVariant(def_id),
                    MirAggregateFields::Ordered(Vec::new()),
                    ty,
                    expr.span,
                ));
            }
            if let Some(konst) = self.context.top_level_consts.get(&def_id).copied() {
                let binding = self.lower_top_level_const_binding(def_id, konst, expr.span)?;
                return Some(MirOperand::Place(MirPlace::local(binding.local)));
            }
            // Size parameters carry symbolic shape operands until instantiation, unless a
            // runtime-axis witness supplies their value.
            if let Some(name) = self.size_params.get(&def_id).copied()
                && let Some(shape) = self
                    .size_param_sources
                    .get(&def_id)
                    .copied()
                    .or_else(|| symbolic_size_index(self.types, name))
            {
                if index_contains_runtime_extent(self.types, shape, &mut FxHashSet::default()) {
                    let mut arguments = Vec::new();
                    let expression = match self.lower_shape_expr(
                        shape,
                        &mut arguments,
                        None,
                        ShapeRelationBoundary::FunctionEntry,
                        0,
                    ) {
                        Ok(expression) => expression,
                        Err(message) => {
                            self.errors.push(MirError::unsupported(expr.span, message));
                            return None;
                        }
                    };
                    // A device body reads the axis extent the launch already carries, as the loop
                    // bounds do: no `f64` shape-size call.
                    if self.is_device_lowering()
                        && let MirShapeExpr::TensorAxis { argument, axis } = &expression
                        && let Some(MirOperand::Place(tensor)) = usize::try_from(*argument)
                            .ok()
                            .and_then(|index| arguments.get(index))
                    {
                        let ty = self.expr_ty(expr)?;
                        return Some(self.assign_temp(
                            MirValueKind::TensorExtent { tensor: MirOperand::Place(tensor.clone()), axis: *axis },
                            ty,
                            expr.span,
                        ));
                    }
                    let scalar = self.runtime_call_value(
                        MirIntrinsic::TensorShapeSize(expression),
                        arguments,
                        MirType::semantic(self.types.primitive(Primitive::Fractus)),
                        expr.span,
                    );
                    // The size name reads as an int, so convert the Fractus shape-size operand
                    // (same pattern as lower/runtime.rs rope shape arguments).
                    let numerus = self.expr_ty(expr)?;
                    return Some(self.runtime_call_value(
                        MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: MirType::semantic(self.types.primitive(Primitive::Fractus)),
                            target_ty: numerus,
                            params: Vec::new(),
                            recovery: None,
                            struct_defaults: Vec::new(),
                        }),
                        vec![scalar],
                        numerus,
                        expr.span,
                    ));
                }
                return Some(MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }));
            }
            if let Some(value) = self.lower_function_value(def_id, expr) {
                return Some(value);
            }
            if !self.context.function_params.contains_key(&def_id) {
                self.errors
                    .push(MirError::unsupported(expr.span, "path that does not resolve to a local value"));
            }
            return None;
        };

        let place = self.adapt_narrowed_place(MirPlace::local(binding.local), Some(binding.ty), expr);
        Some(MirOperand::Place(place))
    }

    /// Lower a folded imported module constant to the constant its interface carries. Text values
    /// stay unlowered (the borrowed interner cannot mint the symbol), so they keep the original
    /// unresolved-path diagnostic. A list constant is rebuilt in the importing function from its
    /// element values, the way a same-module list literal lowers.
    fn lower_imported_constant(&mut self, value: &InterfaceConstValue, expr: &HirExpression) -> Option<MirOperand> {
        if let InterfaceConstValue::List(items) = value {
            let element_ty = match self.normalized_type(expr.ty?) {
                Type::Array(element) => Some(*element),
                _ => None,
            };
            let mut operands = Vec::with_capacity(items.len());
            for item in items {
                operands.push(self.lower_imported_scalar(item, element_ty, expr.span)?);
            }
            return self.construct_array_from_operands(operands, expr);
        }
        self.lower_imported_scalar(value, expr.ty, expr.span)
    }

    /// Lower supported interface scalars; text, nested lists, or out-of-range signed values return
    /// `None`.
    fn lower_imported_scalar(
        &mut self,
        value: &InterfaceConstValue,
        ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirOperand> {
        match value {
            InterfaceConstValue::Int(value) => {
                if let Ok(unsigned) = u64::try_from(*value) {
                    return self.lower_literal(&HirLiteral::Int(unsigned), ty, span);
                }
                let signed = i64::try_from(*value).ok()?;
                Some(MirOperand::Constant(MirConstant::Int(signed)))
            }
            InterfaceConstValue::Float(value) => self.lower_literal(&HirLiteral::Float(*value), ty, span),
            InterfaceConstValue::Bool(value) => Some(MirOperand::Constant(MirConstant::Bool(*value))),
            InterfaceConstValue::Text(_) | InterfaceConstValue::List(_) => None,
        }
    }

    /// Use analyzed types to retain width/policy carriers; some context-free test paths use legacy
    /// constants.
    fn lower_literal(&mut self, literal: &HirLiteral, ty: Option<TypeId>, span: Span) -> Option<MirOperand> {
        match literal {
            HirLiteral::Int(value) => {
                // Bare integer constants lose raw-bit width and display identity. Use a typed temp
                // with zero-extended `UInt` so `bN` parameters validate.
                if let Some(bits_ty) = ty.filter(|ty| matches!(self.normalized_type(*ty), Type::Bits(_))) {
                    return Some(self.assign_temp(
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(*value))),
                        MirType::semantic(bits_ty),
                        span,
                    ));
                }
                // Keep literal carriers consistent with conversion/arithmetic results for equality,
                // keys, and switches.
                if self.literal_ty_is_unsigned(ty) {
                    return Some(MirOperand::Constant(MirConstant::UInt(*value)));
                }
                if let Ok(value) = i64::try_from(*value) {
                    return Some(MirOperand::Constant(MirConstant::Int(value)));
                }
                // An `inf` slot holds the upper half of u64 exactly as `UInt`.
                if self.literal_ty_is_unbounded(ty) {
                    return Some(MirOperand::Constant(MirConstant::UInt(*value)));
                }
                // Upper-half u64 magnitude may not be sign-encoded into `Int(i64)`; semantic
                // analysis already rejected it for signed targets, so reaching here is a contract
                // violation.
                self.errors.push(MirError::unsupported(
                    span,
                    "unsigned integer literal above i64::MAX requires an unsigned target",
                ));
                None
            }
            // A literal beyond `u64` types only as `inf`: an exact bignum constant, never
            // truncated.
            HirLiteral::BigInt(digits) => Some(MirOperand::Constant(inf_literal_constant(digits))),
            // A decimal-typed text literal lowers to its exact scaled carrier through the shared
            // text→carrier conversion; the f64 field never intermediates.
            HirLiteral::FloatText { value, text } if let Some(width) = self.decimal_literal_width(ty) => {
                let Some(interner) = self.context.interner else {
                    // Without the interner the digit text is unreadable; keep the historical float
                    // constant instead of guessing.
                    return Some(MirOperand::Constant(MirConstant::Float(*value)));
                };
                if let Some(carrier) =
                    radix_codegen_shared::decimal::decimal_text_to_carrier(interner.resolve(*text), width)
                {
                    Some(MirOperand::Constant(MirConstant::Int(carrier)))
                } else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "decimal literal carrier is outside the declared width",
                    ));
                    None
                }
            }
            // Non-decimal text literals keep the historical float constant.
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
                let operand = MirOperand::Constant(MirConstant::Float(*value));
                match self.sized_fractus_literal_ty(ty) {
                    Some(ty) => Some(self.assign_temp(MirValueKind::Operand(operand), ty, span)),
                    None => Some(operand),
                }
            }
            HirLiteral::String(value) => Some(MirOperand::Constant(MirConstant::String(*value))),
            HirLiteral::Ascii(value) => {
                let operand = MirOperand::Constant(MirConstant::Ascii(*value));
                // A bare ASCII constant cannot satisfy bounded ASCII or a scalar letter slot; a
                // typed temp preserves the analyzed literal type.
                match ty.filter(|ty| {
                    matches!(
                        self.normalized_type(*ty),
                        Type::BoundedAscii { .. } | Type::Primitive(Primitive::Littera)
                    )
                }) {
                    Some(ty) => Some(self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(ty), span)),
                    None => Some(operand),
                }
            }
            HirLiteral::Bool(value) => Some(MirOperand::Constant(MirConstant::Bool(*value))),
            HirLiteral::Nil => Some(MirOperand::Constant(MirConstant::Nil)),
            HirLiteral::Octeti(sym) => self.lower_octeti_literal(*sym, ty, span),
            HirLiteral::Regex(pattern, flags) => {
                Some(MirOperand::Constant(MirConstant::Regex { pattern: *pattern, flags: *flags }))
            }
            HirLiteral::JsonValor(value) => self.lower_json_valor_literal(value, ty, span),
        }
    }

    /// Find a sized/policy float through aliases; `None` keeps the primitive literal carrier.
    fn sized_fractus_literal_ty(&self, ty: Option<TypeId>) -> Option<MirType> {
        let mut ty = ty?;
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::SizedNumeric(Primitive::Fractus, _) | Type::PolicyFloat(_, _) => {
                    return Some(MirType::semantic(ty));
                }
                _ => return None,
            }
        }
    }

    /// The decimal width of a literal's target type, if any.
    ///
    /// Decimal widths use `Numerus` scaled-integer carriers, not `Fractus` float carriers.
    fn decimal_literal_width(&self, ty: Option<TypeId>) -> Option<NumericWidth> {
        let mut ty = ty?;
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal() => return Some(*width),
                _ => return None,
            }
        }
    }

    /// Use `UInt` for unsigned 64-bit targets and raw bits; narrower integers fit `Int`. Missing
    /// types return false. Width-consistent carriers keep equality and collection keys coherent.
    fn literal_ty_is_unsigned(&self, ty: Option<TypeId>) -> bool {
        let Some(mut ty) = ty else { return false };
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
                | Type::ModularWord(NumericWidth::U64)
                | Type::SaturatingWord(NumericWidth::U64)
                | Type::RangedInt { width: NumericWidth::U64, .. }
                // A raw-bits cell always holds the zero-extended unsigned pattern.
                | Type::Bits(_) => return true,
                _ => return false,
            }
        }
    }

    /// Whether a literal's type is the unbounded `inf` (an `inf` slot holds any integer literal
    /// exactly).
    fn literal_ty_is_unbounded(&self, ty: Option<TypeId>) -> bool {
        ty.is_some_and(|ty| radix_types::numeric_width::is_unbounded_integer_type(self.types, ty))
    }

    /// Decode byte text through the context interner and build typed byte-list storage when
    /// applicable. Missing type is an error; without an interner the isolated-builder fallback is
    /// an empty byte constant.
    fn lower_octeti_literal(&mut self, sym: Symbol, ty: Option<TypeId>, span: Span) -> Option<MirOperand> {
        if ty.is_none() {
            self.errors
                .push(MirError::missing_type(span, "list<b8> literal"));
            return None;
        }
        let Some(interner) = self.context.interner else {
            return Some(MirOperand::Constant(MirConstant::Octeti(Vec::new())));
        };
        let raw = interner.resolve(sym);
        let Ok(bytes) = radix_lexer::octeti_literal::decode_octeti_hex(raw) else {
            self.errors.push(MirError::unsupported(
                span,
                "list<b8> literal failed decode before MIR lowering",
            ));
            return None;
        };
        // A byte literal is a `lista<b8>`, so it lowers to a list of byte patterns typed by the
        // cell; the opaque `Octeti` constant remains only for a legacy primitive-typed slot.
        if let Some(list_ty) = ty.filter(|ty| self.is_bits_byte_list(*ty)) {
            let items = bytes
                .into_iter()
                .map(|byte| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::UInt(u64::from(byte)))))
                .collect();
            return Some(self.construct_temp(
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(items),
                MirType::semantic(list_ty),
                span,
            ));
        }
        Some(MirOperand::Constant(MirConstant::Octeti(bytes)))
    }

    /// Whether `ty` is `lista<b8>` (aliases looked through).
    fn is_bits_byte_list(&self, mut ty: TypeId) -> bool {
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        let Type::Array(mut element) = *self.types.get(ty) else {
            return false;
        };
        while let Type::Alias(_, inner) = self.types.get(element) {
            element = *inner;
        }
        matches!(self.types.get(element), Type::Bits(radix_types::BitsWidth::B8))
    }

    /// Dispatch shaped lifts before scalar operations; retain typed payloads and the exact
    /// signed-minimum literal.
    fn lower_unary(&mut self, op: HirUnOp, operand: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        if let Some(lift) = self.tensor_lift_unary_op(op, operand) {
            return self.lower_tensor_lift(lift, &[operand], expr);
        }
        if op == HirUnOp::Neg
            && let Some(lowered) = self.lower_register_negate(operand, expr)
        {
            return lowered;
        }
        if op == HirUnOp::Not
            && let Some(lowered) = self.lower_register_not(operand, expr)
        {
            return lowered;
        }
        if matches!(op, HirUnOp::Neg | HirUnOp::Not)
            && let Some(lowered) = self.lower_lista_negate(op, operand, expr)
        {
            return lowered;
        }
        let mir_op = mir_un_op(op);
        // `-9223372036854775808`: the magnitude 2^63 has no `Int(i64)` form, but its negation is
        // exactly `i64::MIN` (an untyped constant is an exact value), so the negated literal is one
        // constant.
        if op == HirUnOp::Neg
            && let HirExpressionKind::Literal(HirLiteral::Int(magnitude)) = &operand.kind
            && *magnitude == i64::MIN.unsigned_abs()
            && !self.literal_ty_is_unsigned(operand.ty)
        {
            return Some(MirOperand::Constant(MirConstant::Int(i64::MIN)));
        }
        let op = mir_op;
        let operand_expr = operand;
        let mut operand = self.lower_expr_value(operand_expr)?;
        let mut ty = self.expr_ty(expr)?;
        if op == MirUnOp::Neg {
            let operand_ty = self.expr_ty(operand_expr)?;
            let (operand_marker, operand_payload) = self.types.peel_access_marker(operand_ty.semantic_id());
            ty = MirType::semantic(self.types.peel_access_marker(ty.semantic_id()).1);
            if operand_marker.is_some() {
                // Parameter slots already hold payloads; type the operand/result as payloads so MIR
                // does not negate a nonnumeric access wrapper.
                operand = self.assign_temp(
                    MirValueKind::Operand(operand),
                    MirType::semantic(operand_payload),
                    operand_expr.span,
                );
            }
        }

        Some(self.assign_temp(MirValueKind::Unary { op, operand }, ty, expr.span))
    }

    /// Carry the target type for runtime variant testing; null-presence tests use the dedicated
    /// unary operation.
    fn lower_type_check(
        &mut self,
        positive: bool,
        ty: TypeId,
        expr: &HirExpression,
        outer: &HirExpression,
    ) -> Option<MirOperand> {
        let operand = self.lower_expr_value(expr)?;
        let result_ty = self.expr_ty(outer)?;
        // Null tests inspect presence, not variant identity; retain the unary nil-probe path.
        if matches!(self.types.get(ty), Type::Primitive(Primitive::Nihil)) {
            return Some(self.lower_nil_test(positive, operand, result_ty, outer.span));
        }
        Some(self.runtime_call_value(
            MirIntrinsic::TypeCheck(MirTypeCheckOp { positive, ty: MirType::semantic(ty) }),
            vec![operand],
            result_ty,
            outer.span,
        ))
    }

    /// Dispatch a typed binary expression by operand family before scalar primitive lowering.
    ///
    /// The caller supplies the operands and enclosing result type consistently.
    /// Tensor/register/list lifts precede scalar short-circuiting; boolean `And`/`Or` conditionally
    /// evaluate the RHS. Other families may use conversions, runtime calls, or CFGs rather than one
    /// MIR binary value.
    ///
    /// # Errors
    /// Returns `None` for missing facts or unsupported lowering; errors and partial MIR may remain.
    pub fn lower_binary(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // A scalar operator over tensors is one elementwise lift; both operands are always
        // evaluated, so it precedes the short-circuit.
        if let Some(lift) = self.tensor_lift_binary_op(op, lhs, rhs) {
            return self.lower_tensor_lift(lift, &[lhs, rhs], expr);
        }
        // A scalar operator against a register vector or matrix unrolls per lane.
        if let Some(lowered) = self.lower_register_lift_binary(op, lhs, rhs, expr) {
            return lowered;
        }
        // List `% ÷ ⊙ ⊘` are elementwise collection ops, not scalar or glyph products.
        if matches!(
            op,
            HirBinOp::Mod | HirBinOp::TrueDiv | HirBinOp::Hadamard | HirBinOp::HadamardDiv
        ) && self.is_lista_or_queue_stack_arithmetic_operand(lhs, rhs)
        {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        // `et` / `aut` over a `lista<bivalens>` lift per element; both sides are always evaluated,
        // so this precedes the short-circuit.
        if matches!(op, HirBinOp::And | HirBinOp::Or)
            && expr.ty.is_some_and(|ty| {
                matches!(
                    self.normalized_type(ty),
                    Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                )
            })
        {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::And | HirBinOp::Or) {
            return self.lower_logical_short_circuit(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::Is | HirBinOp::IsNot)
            && let Some(predicate) = self.lower_is_predicate(op, lhs, rhs, expr)
        {
            return Some(predicate);
        }
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) {
            return self.lower_between_comparison(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::InRange | HirBinOp::NotInRange) {
            return self.lower_range_membership(op == HirBinOp::NotInRange, lhs, rhs, expr);
        }
        // Glyph products dispatch by operand family before the primitive `mir_bin_op` fallback
        // (which fails them closed).
        if op.is_glyph_product() {
            return self.lower_glyph_product(op, lhs, rhs, expr);
        }
        if op == HirBinOp::TrueDiv {
            return self.lower_true_division(lhs, rhs, expr);
        }
        // Numeric tensor/vector/matrix `+`/`-` take the live `addita`/`subtrahe` method paths
        // (`TensorAdd` / `TensorSub`), never primitive scalar ops.
        if matches!(op, HirBinOp::Add | HirBinOp::Sub) && self.is_addita_plus_operands(lhs, rhs) {
            return self.lower_glyph_product(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
            return self.lower_fuzzy_comparison(op, lhs, rhs, expr);
        }
        // Numeric collection arithmetic has a dedicated MIR collection-op seam: every pair reaches
        // the runner, which pairs the live lengths (a capacity never stands in for one).
        if matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div)
            && self.is_lista_or_queue_stack_arithmetic_operand(lhs, rhs)
        {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        // `≺ ≻ ≤ ≥ ≅ ≇` over a numeric list lift per element to a `lista<bivalens>` (the
        // typechecker types the result as a list; a whole-value `≅` over non-numeric lists stays
        // one `bivalens`).
        if matches!(
            op,
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq | HirBinOp::ApproxEq | HirBinOp::ApproxNotEq
        ) && expr.ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(ty),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
            )
        }) {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq)
            && lhs
                .ty
                .is_some_and(|ty| matches!(self.types.get(self.types.peel_access_marker(ty).1), Type::Tuple(_)))
        {
            return self.lower_tuple_order(op, lhs, rhs, expr);
        }
        // Enum order uses declared discriminants, with checked rows keyed by the left operand, not
        // runtime tag order.
        if matches!(op, HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq)
            && let Some(rows) = self
                .context
                .tensor_edge_policies
                .ordo_order
                .comparisons
                .get(&lhs.id)
                .cloned()
        {
            return self.lower_ordo_order_compare(op, &rows, lhs, rhs, expr);
        }
        let Some(mir_op) = mir_bin_op(op) else {
            self.errors
                .push(MirError::unsupported(expr.span, "binary operator without a MIR primitive"));
            return None;
        };
        // The decimal d64-scale join is the shared comparison join: ordering and the ≅/≈
        // value-equality tiers both widen decimal operands at the d64 carrier before the bool op.
        let (mut lhs_value, mut rhs_value) = if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) {
            self.lower_decimal_join_operands(lhs, rhs)?
        } else {
            (self.lower_expr_value(lhs)?, self.lower_expr_value(rhs)?)
        };
        if matches!(
            op,
            HirBinOp::Add | HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
        ) {
            lhs_value = self.widen_bounded_cord_operand(lhs_value, lhs)?;
            rhs_value = self.widen_bounded_cord_operand(rhs_value, rhs)?;
        }
        let ty = self.expr_ty(expr)?;

        Some(self.assign_temp(
            MirValueKind::Binary { op: mir_op, lhs: lhs_value, rhs: rhs_value },
            ty,
            expr.span,
        ))
    }

    /// Widen bounded text operands to the unbounded textus carrier required by MIR.
    fn widen_bounded_cord_operand(&mut self, operand: MirOperand, expr: &HirExpression) -> Option<MirOperand> {
        let source_ty = self.expr_ty(expr)?;
        if !matches!(
            self.normalized_type(source_ty.semantic_id()),
            Type::BoundedTextus { .. } | Type::BoundedAscii { .. }
        ) {
            return Some(operand);
        }
        let target_ty = MirType::semantic(self.types.primitive(Primitive::Textus));
        Some(self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                struct_defaults: Vec::new(),
            }),
            vec![operand],
            target_ty,
            expr.span,
        ))
    }

    /// Lower argument `index` (receiver excluded) of a collection runtime call. The text operands
    /// the MIR validator requires to be exactly `textus` (`starts_with`/`ends_with`/`split`
    /// separator, `replace` pair) widen from the ASCII family first.
    pub(super) fn lower_collection_call_arg(
        &mut self,
        op: MirCollectionOp,
        index: usize,
        arg: &HirExpression,
    ) -> Option<MirOperand> {
        let lowered = self.lower_call_arg_value(arg)?;
        let text_operand = match op {
            MirCollectionOp::StartsWith | MirCollectionOp::EndsWith | MirCollectionOp::Split => index == 0,
            MirCollectionOp::Replace => index < 2,
            _ => false,
        };
        if text_operand {
            self.widen_text_argument(lowered, arg)
        } else {
            Some(lowered)
        }
    }

    /// Widen an ASCII-family text argument to the `textus` carrier the MIR text rows require. The
    /// checker admits bare `ascii` and `ascii<1>` where `textus` is expected (implicit ASCII
    /// widening) and retypes the argument expression to the parameter, so the operand's own carrier
    /// is read from MIR. Bare `ascii` is retyped the way `let string t ← x` retypes it; a bounded
    /// cord takes the `↦ textus` copy.
    fn widen_text_argument(&mut self, operand: MirOperand, expr: &HirExpression) -> Option<MirOperand> {
        let textus = MirType::semantic(self.types.primitive(Primitive::Textus));
        let carrier = self.operand_carrier_ty(&operand);
        match carrier.map(|ty| self.normalized_type(ty.semantic_id())) {
            Some(Type::Primitive(Primitive::Ascii)) => {
                Some(self.assign_temp(MirValueKind::Operand(operand), textus, expr.span))
            }
            Some(Type::BoundedTextus { .. } | Type::BoundedAscii { .. }) => {
                let source_ty = carrier?;
                Some(self.runtime_call_value(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty,
                        target_ty: textus,
                        params: Vec::new(),
                        recovery: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![operand],
                    textus,
                    expr.span,
                ))
            }
            _ => Some(operand),
        }
    }

    /// Infer an ASCII constant's carrier or look up a temp/plain local in builder storage.
    /// Other constants, projected places, and unknown IDs return `None`.
    fn operand_carrier_ty(&self, operand: &MirOperand) -> Option<MirType> {
        match operand {
            MirOperand::Constant(MirConstant::Ascii(_)) => {
                Some(MirType::semantic(self.types.primitive(Primitive::Ascii)))
            }
            MirOperand::Temp(temp) => self.temps.iter().find(|t| t.id == *temp).map(|t| t.ty),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Local(local) => self.locals.iter().find(|l| l.id == local).map(|l| l.ty),
                MirPlaceBase::Temp(temp) => self.temps.iter().find(|t| t.id == temp).map(|t| t.ty),
            },
            _ => None,
        }
    }

    /// Lower an `ordo` ordering comparison by converting both operands to their declared
    /// discriminants and comparing the integers.
    fn lower_ordo_order_compare(
        &mut self,
        op: HirBinOp,
        rows: &[(DefId, i64)],
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let int_ty = self.types.primitive(Primitive::Numerus);
        let lhs_value = self.lower_ordo_operand_discriminant(lhs, rows, int_ty)?;
        let rhs_value = self.lower_ordo_operand_discriminant(rhs, rows, int_ty)?;
        let mir_op = mir_bin_op(op)?;
        let result_ty = self.expr_ty(expr)?;
        Some(self.assign_temp(
            MirValueKind::Binary { op: mir_op, lhs: lhs_value, rhs: rhs_value },
            result_ty,
            expr.span,
        ))
    }

    /// Convert one `ordo` operand to its declared discriminant: an equality chain over the members,
    /// in declaration order, that writes one integer temp — the same shape `lower_ordo_conversio`
    /// emits for `Ordo ↦ numerus`.
    fn lower_ordo_operand_discriminant(
        &mut self,
        source: &HirExpression,
        rows: &[(DefId, i64)],
        int_ty: TypeId,
    ) -> Option<MirOperand> {
        let span = source.span;
        let source_ty = self.expr_ty(source)?;
        let value = self.lower_expr_value(source)?;
        let mir_int_ty = MirType::semantic(int_ty);
        let result = MirPlace::temp(self.push_temp(mir_int_ty, span));
        let join_id = self.fresh_block(span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let mut reaches_join = false;

        for (variant, declared) in rows {
            let probe = self.construct_temp(
                MirAggregateKind::EnumVariant(*variant),
                MirAggregateFields::Ordered(Vec::new()),
                source_ty,
                span,
            );
            let condition = self.binary_temp(MirBinOp::Eq, value.clone(), probe, bool_ty, span);
            let then_id = self.fresh_block(span);
            let else_id = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                span,
            );
            self.switch_to(then_id);
            self.assign(
                result.clone(),
                MirOperand::Constant(MirConstant::Int(*declared)),
                mir_int_ty,
                span,
            );
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
            self.switch_to(else_id);
        }

        // Every `ordo` value is one of the members, so the fall-through cannot be reached.
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
        Some(MirOperand::Place(result))
    }

    /// Collection membership evaluates the RHS collection before the LHS needle; negation shares
    /// `Contains`.
    fn lower_between_comparison(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let collection = self.lower_expr_value(rhs)?;
        let value = self.lower_expr_value(lhs)?;
        let ty = self.expr_ty(expr)?;
        let contained = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Contains),
            vec![collection, value],
            ty,
            expr.span,
        );
        if op == HirBinOp::Between {
            return Some(contained);
        }
        // `∉` is the existing boolean negation of the same `Contains` call.
        Some(self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: contained }, ty, expr.span))
    }

    /// Use joined decimal carriers and fixed relative/absolute tolerances for approximate
    /// comparison.
    fn lower_fuzzy_comparison(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // Fuzzy equality joins decimal operands at the d64 scale like every other comparison tier;
        // raw scaled carriers would compare a d64 carrier against a peer at another scale.
        let (lhs, rhs) = self.lower_decimal_join_operands(lhs, rhs)?;
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Approximate),
            vec![
                lhs,
                rhs,
                MirOperand::Constant(MirConstant::Float(1e-9)),
                MirOperand::Constant(MirConstant::Float(0.0)),
                MirOperand::Constant(MirConstant::Bool(matches!(op, HirBinOp::FuzzyNotEq))),
            ],
            ty,
            expr.span,
        ))
    }

    /// Evaluate needle first. Step-free literal bounds become scalar comparisons without an
    /// interval object; other ranges use `IntervalContains`. Exclusive/inclusive bounds select
    /// `<`/`<=`; negate last.
    fn lower_range_membership(
        &mut self,
        negated: bool,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let value = self.lower_expr_value(lhs)?;
        let contained = if let HirExpressionKind::Intervallum { start, end, step: None, kind } = &rhs.kind {
            let low = self.lower_expr_value(start)?;
            let high = self.lower_expr_value(end)?;
            let upper = if matches!(kind, HirRangeKind::Inclusive) {
                MirBinOp::LtEq
            } else {
                MirBinOp::Lt
            };
            let above = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::GtEq, lhs: value.clone(), rhs: low },
                ty,
                expr.span,
            );
            let below = self.assign_temp(MirValueKind::Binary { op: upper, lhs: value, rhs: high }, ty, expr.span);
            self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::And, lhs: above, rhs: below },
                ty,
                expr.span,
            )
        } else {
            let interval = self.lower_expr_value(rhs)?;
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::IntervalContains),
                vec![interval, value],
                ty,
                expr.span,
            )
        };
        if !negated {
            return Some(contained);
        }
        Some(self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: contained }, ty, expr.span))
    }

    /// `÷`: integer operands convert to `f64` and divide; float and decimal operands lower exactly
    /// like `/`. An integer zero divisor traps through a discarded integer `1 / divisor`, which
    /// fails with the runtime's standard division error.
    fn lower_true_division(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let lhs_ty = self.expr_ty(lhs)?;
        let rhs_ty = self.expr_ty(rhs)?;
        let is_integer = |this: &Self, ty: MirType| {
            let semantic = this.types.peel_access_marker(ty.semantic_id()).1;
            // `wrapping` and `saturating` words are integers too.
            matches!(
                this.normalized_type(semantic),
                Type::Primitive(Primitive::Numerus)
                    | Type::SizedNumeric(Primitive::Numerus, _)
                    | Type::ModularWord(_)
                    | Type::SaturatingWord(_)
                    | Type::RangedInt { .. }
            ) && !matches!(
                this.normalized_type(semantic),
                Type::SizedNumeric(_, width) if width.is_decimal()
            )
        };
        if !(is_integer(self, lhs_ty) && is_integer(self, rhs_ty)) {
            let (lhs, rhs) = self.lower_decimal_join_operands(lhs, rhs)?;
            return Some(self.assign_temp(MirValueKind::Binary { op: MirBinOp::Div, lhs, rhs }, ty, expr.span));
        }
        let lhs_value = self.lower_expr_value(lhs)?;
        let rhs_value = self.lower_expr_value(rhs)?;
        // The discarded `1 / divisor` is an intentional zero trap, not dead code. Only a known
        // nonzero constant can omit it.
        if !matches!(
            rhs_value,
            MirOperand::Constant(MirConstant::Int(value)) if value != 0
        ) && !matches!(
            rhs_value,
            MirOperand::Constant(MirConstant::UInt(value)) if value != 0
        ) {
            let one = MirOperand::Constant(MirConstant::Int(1));
            self.binary_temp(MirBinOp::Div, one, rhs_value.clone(), rhs_ty, expr.span);
        }
        // Validate conversions against a constant's actual MIR primitive carrier, not its possibly
        // narrower HIR contextual type.
        let convert = |this: &mut Self, value: MirOperand, source_ty: MirType| {
            let source_ty = match &value {
                MirOperand::Constant(MirConstant::Int(_)) => {
                    MirType::semantic(this.types.primitive(Primitive::Numerus))
                }
                MirOperand::Constant(MirConstant::UInt(_)) => this
                    .types
                    .find_sized_numeric(Primitive::Numerus, NumericWidth::U64)
                    .map_or_else(
                        || MirType::semantic(this.types.primitive(Primitive::Numerus)),
                        MirType::semantic,
                    ),
                _ => source_ty,
            };
            this.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty: ty,
                    params: Vec::new(),
                    recovery: None,
                    struct_defaults: Vec::new(),
                }),
                vec![value],
                ty,
                expr.span,
            )
        };
        let lhs_float = convert(self, lhs_value, lhs_ty);
        let rhs_float = convert(self, rhs_value, rhs_ty);
        Some(self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Div, lhs: lhs_float, rhs: rhs_float },
            ty,
            expr.span,
        ))
    }

    /// Compare built-in-orderable tuples lexicographically; user-method element ordering is not
    /// expanded and is diagnosed.
    fn lower_tuple_order(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let tuple_ty = lhs.ty?;
        if radix_types::ordering::builtin_ordering_kind(self.types, tuple_ty).is_none() {
            self.errors.push(MirError::unsupported(
                expr.span,
                "tuple ordering over a genus element is not lowered on MIR",
            ));
            return None;
        }
        let lhs_value = self.lower_expr_value(lhs)?;
        let rhs_value = self.lower_expr_value(rhs)?;
        let numerus = MirType::semantic(self.types.primitive(Primitive::Numerus));
        let ordering = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Compare),
            vec![lhs_value, rhs_value],
            numerus,
            expr.span,
        );
        let mir_op = mir_bin_op(op)?;
        let ty = self.expr_ty(expr)?;
        Some(self.assign_temp(
            MirValueKind::Binary { op: mir_op, lhs: ordering, rhs: MirOperand::Constant(MirConstant::Int(0)) },
            ty,
            expr.span,
        ))
    }

    /// Store both branch outcomes in one temp: block-local value IDs cannot carry a result across
    /// the join.
    fn lower_logical_short_circuit(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let result = self.push_temp(ty, expr.span);
        let result_place = MirPlace::temp(result);
        let lhs_value = self.lower_expr_value(lhs)?;

        let rhs_id = self.fresh_block(rhs.span);
        let settled_id = self.fresh_block(expr.span);
        let join_id = self.fresh_block(expr.span);
        let (then_block, else_block, settled_value) = match op {
            HirBinOp::And => (rhs_id, settled_id, false),
            HirBinOp::Or => (settled_id, rhs_id, true),
            _ => return None,
        };

        self.terminate_current(
            MirTerminatorKind::Branch { condition: lhs_value, then_block, else_block },
            expr.span,
        );

        self.switch_to(rhs_id);
        let rhs_value = self.lower_expr_value(rhs)?;
        self.assign(result_place.clone(), rhs_value, ty, rhs.span);
        let rhs_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        self.switch_to(settled_id);
        self.assign(
            result_place.clone(),
            MirOperand::Constant(MirConstant::Bool(settled_value)),
            ty,
            expr.span,
        );
        let settled_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        if rhs_reaches || settled_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }

        Some(MirOperand::Temp(result))
    }

    /// Type omitted nil as the declared payload for MIR-ID callees lacking optional flags; absent
    /// imported types retain bare nil.
    fn omitted_optional_operand(&mut self, ty: Option<TypeId>, span: Span) -> MirOperand {
        // Imported parameter metadata omits types; its optional signature flag admits bare nil.
        let Some(ty) = ty else {
            return MirOperand::Constant(MirConstant::Nil);
        };
        // A `ref`/`mut` parameter's MIR slot is the referent, not the view.
        let (_, ty) = self.types.peel_access_marker(ty);
        let ty = MirType::semantic(ty);
        self.assign_temp(MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)), ty, span)
    }

    /// Construct all fields with type zeros rather than authored defaults for an uninitialized
    /// mutable local.
    fn type_zero_struct_operand(&mut self, def_id: DefId, mir_ty: MirType, span: Span) -> Option<MirOperand> {
        let fields = self.materialize_struct_fields(def_id, &[], &aggregate::StructFieldFill::AllZero, span)?;
        Some(self.construct_temp(
            MirAggregateKind::Struct(def_id),
            MirAggregateFields::Named(fields),
            mir_ty,
            span,
        ))
    }

    /// Use the first declared variant and zero each payload field for deterministic initialization.
    /// Missing variants or payload metadata are diagnosed instead of inventing an enum
    /// representation.
    fn type_zero_enum_operand(&mut self, def_id: DefId, mir_ty: MirType, span: Span) -> Option<MirOperand> {
        let variants = self
            .context
            .enum_variants
            .get(&def_id)
            .cloned()
            .unwrap_or_default();
        let Some(&first) = variants.first() else {
            self.errors.push(MirError::unsupported(
                span,
                "enum type zero-init before MIR lowering completed: enum has no variants",
            ));
            return None;
        };
        let Some(field_names) = self.context.variant_fields.get(&first).cloned() else {
            self.errors.push(MirError::unsupported(
                span,
                "enum type zero-init before MIR lowering completed: variant payload metadata missing",
            ));
            return None;
        };
        let mut fields = Vec::with_capacity(field_names.len());
        for name in field_names {
            let Some(field_ty) = self
                .context
                .variant_field_tys
                .get(&first)
                .and_then(|tys| tys.get(&name))
                .copied()
            else {
                self.errors.push(MirError::unsupported(
                    span,
                    "enum type zero-init before MIR lowering completed: variant payload type metadata missing",
                ));
                return None;
            };
            let value = self.type_zero_operand(field_ty.semantic_id(), span)?;
            fields.push(MirNamedOperand { name, value });
        }
        Some(self.construct_temp(
            MirAggregateKind::EnumVariant(first),
            MirAggregateFields::Named(fields),
            mir_ty,
            span,
        ))
    }

    /// Type-shaped zero/default used at MIR lowering sites for voluntary slots.
    pub(super) fn type_zero_operand(&mut self, ty: TypeId, span: Span) -> Option<MirOperand> {
        let mir_ty = MirType::semantic(ty);
        match self.normalized_type(ty) {
            Type::Primitive(Primitive::Fractus) => Some(MirOperand::Constant(MirConstant::Float(0.0))),
            Type::Primitive(Primitive::Bivalens) => Some(MirOperand::Constant(MirConstant::Bool(false))),
            Type::Primitive(Primitive::Nihil | Primitive::Ignotum) | Type::Option(_) => {
                Some(MirOperand::Constant(MirConstant::Nil))
            }
            Type::Primitive(Primitive::Vacuum) => Some(MirOperand::Constant(MirConstant::Unit)),
            Type::Primitive(Primitive::Numerus) => Some(MirOperand::Constant(MirConstant::Int(0))),
            // Bare zeros have primitive types; typed temps retain sized slot types for field/local
            // validation.
            Type::SizedNumeric(Primitive::Numerus, _) => {
                Some(self.assign_temp(MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))), mir_ty, span))
            }
            // A policy-float cell zero-inits as the bare float of its width.
            Type::SizedNumeric(Primitive::Fractus, _) | Type::PolicyFloat(_, _) => Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                mir_ty,
                span,
            )),
            Type::Primitive(Primitive::Textus | Primitive::Ascii) => {
                Some(MirOperand::Constant(MirConstant::String(self.context.empty_textus)))
            }
            Type::Primitive(Primitive::Octeti) => Some(MirOperand::Constant(MirConstant::Octeti(Vec::new()))),
            Type::Primitive(Primitive::Regex) => {
                self.errors.push(MirError::unsupported(
                    span,
                    "regex type zero-init before MIR lowering completed",
                ));
                None
            }
            Type::Primitive(Primitive::Match) => {
                self.errors
                    .push(MirError::unsupported(span, "regex match type zero-init"));
                None
            }
            Type::Union(members) => {
                let nihil = self.types.primitive(Primitive::Nihil);
                if members.contains(&nihil) {
                    Some(MirOperand::Constant(MirConstant::Nil))
                } else {
                    // Without nil, choose the first member's zero and type it as the union for
                    // destination validation.
                    let Some(&first) = members.first() else {
                        self.errors.push(MirError::unsupported(
                            span,
                            "union type zero-init before MIR lowering completed: union has no members",
                        ));
                        return None;
                    };
                    let member_zero = self.type_zero_operand(first, span)?;
                    Some(self.assign_temp(MirValueKind::Operand(member_zero), mir_ty, span))
                }
            }
            Type::Array(_) => Some(self.construct_temp(
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(Vec::new()),
                mir_ty,
                span,
            )),
            Type::Map(_, _) | Type::Ledger(_, _) => {
                Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(Vec::new()), mir_ty, span))
            }
            Type::Set(_) => {
                Some(self.construct_temp(MirAggregateKind::Set, MirAggregateFields::Ordered(Vec::new()), mir_ty, span))
            }
            Type::Sparsa(_, _) => Some(self.construct_temp(
                MirAggregateKind::SparseTensor,
                MirAggregateFields::Ordered(Vec::new()),
                mir_ty,
                span,
            )),
            Type::Struct(def_id) => self.type_zero_struct_operand(*def_id, mir_ty, span),
            Type::Enum(def_id) => self.type_zero_enum_operand(*def_id, mir_ty, span),
            _ => {
                self.errors
                    .push(MirError::unsupported(span, "type zero-init before MIR lowering completed"));
                None
            }
        }
    }

    /// Intercept imported type tests and nil probes; `None` also means the generic equality path
    /// should handle it.
    fn lower_is_predicate(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        if let HirExpressionKind::Field(object, member) = &rhs.kind
            && let HirExpressionKind::Path(import_def) = &object.kind
            && let Some(target_ty) = self
                .context
                .imported_type_members
                .get(&(*import_def, *member))
                .copied()
        {
            let operand = self.lower_expr_value(lhs)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: matches!(op, HirBinOp::Is), ty: target_ty }),
                vec![operand],
                result_ty,
                expr.span,
            ));
        }
        if matches!(rhs.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
            let operand = self.lower_expr_value(lhs)?;
            return Some(self.lower_nil_test(matches!(op, HirBinOp::Is), operand, result_ty, expr.span));
        }
        if matches!(lhs.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
            let operand = self.lower_expr_value(rhs)?;
            return Some(self.lower_nil_test(matches!(op, HirBinOp::Is), operand, result_ty, expr.span));
        }
        None
    }

    /// `est nihil` → `IsNil`, `non est nihil` → `IsNotNil`.
    fn lower_nil_test(&mut self, positive: bool, operand: MirOperand, result_ty: MirType, span: Span) -> MirOperand {
        let op = if positive { MirUnOp::IsNil } else { MirUnOp::IsNotNil };
        self.assign_temp(MirValueKind::Unary { op, operand }, result_ty, span)
    }

    /// Only effect-free fallback operands may use eager coalescing; other fallbacks require a
    /// nil-guarded branch.
    fn lower_coalesce(&mut self, lhs: &HirExpression, rhs: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        // `vel` over a tensor fills each `nihil` element; both operands are evaluated.
        if let Some(lift) = self.tensor_lift_binary_op(HirBinOp::Coalesce, lhs, rhs) {
            return self.lower_tensor_lift(lift, &[lhs, rhs], expr);
        }
        if rhs.is_effect_free_operand() {
            let value = self.lower_expr_value(lhs)?;
            let fallback = self.lower_expr_value(rhs)?;
            let ty = self.expr_ty(expr)?;
            return Some(self.assign_temp(
                MirValueKind::Option(MirOptionOp::Coalesce { value, fallback }),
                ty,
                expr.span,
            ));
        }
        self.lower_coalesce_short_circuit(lhs, rhs, expr)
    }

    /// Guard effectful fallback evaluation; carry a proven-present payload only for a nonnullable
    /// result.
    fn lower_coalesce_short_circuit(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let result = self.push_temp(ty, expr.span);
        let result_place = MirPlace::temp(result);
        let value = self.lower_expr_value(lhs)?;
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let is_nil = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::IsNil, operand: value.clone() },
            bivalens,
            lhs.span,
        );

        let fallback_id = self.fresh_block(rhs.span);
        let present_id = self.fresh_block(lhs.span);
        let join_id = self.fresh_block(expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_nil, then_block: fallback_id, else_block: present_id },
            expr.span,
        );

        self.switch_to(fallback_id);
        let fallback = self.lower_expr_value(rhs)?;
        self.assign(result_place.clone(), fallback, ty, rhs.span);
        let fallback_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        self.switch_to(present_id);
        // WHY: a nullable result (`T ∪ nihil vel T ∪ nihil`) keeps the option carrier; a
        // non-nullable result takes the proven-present payload.
        let result_nullable = expr.ty.is_some_and(|ty| {
            self.types.nullable_inner(ty).is_some()
                || self
                    .types
                    .equals(ty, self.types.primitive(Primitive::Nihil))
        });
        let lhs_nullable = lhs
            .ty
            .is_some_and(|ty| self.types.nullable_inner(ty).is_some());
        let present = if lhs_nullable && !result_nullable {
            self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value, mode: MirOptionUnwrapMode::Assume }),
                ty,
                lhs.span,
            )
        } else {
            value
        };
        self.assign(result_place, present, ty, lhs.span);
        let present_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        if fallback_reaches || present_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }
        Some(MirOperand::Temp(result))
    }

    /// Guard effectful link operands when the base is nullable; absent bases must not evaluate
    /// them. Nonnullable bases and effect-free operands use one option-chain operation. `None`
    /// propagates missing receiver types or link-construction failure; partial CFG may remain.
    pub(super) fn lower_option_chain_guarded(
        &mut self,
        base: &MirOperand,
        base_ty: Option<TypeId>,
        operands_effect_free: bool,
        ty: MirType,
        span: Span,
        build: impl FnOnce(&mut Self, &MirOperand) -> Option<MirOptionChainLink>,
    ) -> Option<MirOperand> {
        // WHY: a place operand would otherwise be read once by the nil test and again after
        // effectful index/call operands. Capture the receiver now, before the guard and before
        // those operands run.
        let base = if let MirOperand::Place(place) = base {
            let base_ty = MirType::semantic(base_ty?);
            self.assign_temp(MirValueKind::Operand(MirOperand::Place(place.clone())), base_ty, span)
        } else {
            base.clone()
        };
        let base_nullable = base_ty.is_some_and(|ty| self.types.nullable_inner(ty).is_some());
        if operands_effect_free || !base_nullable {
            let link = build(self, &base)?;
            return Some(self.assign_temp(MirValueKind::Option(MirOptionOp::Chain { base, link }), ty, span));
        }
        let result = self.push_temp(ty, span);
        let result_place = MirPlace::temp(result);
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bivalens));
        let is_nil = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::IsNil, operand: base.clone() },
            bivalens,
            span,
        );
        let absent_id = self.fresh_block(span);
        let present_id = self.fresh_block(span);
        let join_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_nil, then_block: absent_id, else_block: present_id },
            span,
        );

        self.switch_to(absent_id);
        let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), ty, span);
        self.assign(result_place.clone(), none, ty, span);
        let absent_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        self.switch_to(present_id);
        let link = build(self, &base)?;
        let chained = self.assign_temp(MirValueKind::Option(MirOptionOp::Chain { base: base.clone(), link }), ty, span);
        self.assign(result_place, chained, ty, span);
        let present_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        if absent_reaches || present_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
        Some(MirOperand::Temp(result))
    }

    /// Create a fresh value definition and append its store; sealed-frontier errors go through
    /// `append_stmt`.
    fn assign(&mut self, place: MirPlace, operand: MirOperand, ty: MirType, span: Span) {
        let value = self.new_value(MirValueKind::Operand(operand), ty, span);
        self.append_stmt(MirStatement { kind: MirStatementKind::Assign { place, value }, span });
    }

    /// Return addressable temporary storage, not a block-local value ID, for subsequent
    /// computation.
    fn assign_temp(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirOperand {
        MirOperand::Temp(self.assign_new_temp(kind, ty, span))
    }

    /// Allocate the typed destination before assigning a fresh value definition into it.
    fn assign_new_temp(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirTempId {
        let temp = self.push_temp(ty, span);
        let value = self.new_value(kind, ty, span);
        self.append_stmt(MirStatement { kind: MirStatementKind::Assign { place: MirPlace::temp(temp), value }, span });
        temp
    }

    /// Track direct local closure callees, clearing stale metadata on non-closure replacement.
    fn record_closure_destination(&mut self, destination: &MirPlace, value: &MirOperand) {
        if !destination.projections.is_empty() {
            return;
        }
        let MirPlaceBase::Local(local) = destination.base else {
            return;
        };
        if let Some(closure) = self.closure_callee_for_operand(value) {
            self.closure_local_callees.insert(local, closure);
        } else {
            self.closure_local_callees.remove(&local);
        }
    }

    /// Allocate storage and emit aggregate construction in field order at the current frontier.
    fn construct_temp(
        &mut self,
        kind: MirAggregateKind,
        fields: MirAggregateFields,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        let temp = self.push_temp(ty, span);
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(temp),
                aggregate: MirAggregate { kind, ty, fields },
            },
            span,
        });
        MirOperand::Temp(temp)
    }

    /// Name constructor arguments using variant payload declaration order.
    ///
    /// `variant` must have context metadata and matching arity; zero arguments with zero fields is
    /// a valid unit payload. On mismatch, records an error and returns ordered recovery fields.
    /// That fallback is not success: the enclosing lowering must reject the accumulated error.
    pub fn variant_payload(&mut self, variant: DefId, args: Vec<MirOperand>, span: Span) -> MirAggregateFields {
        let Some(field_names) = self.context.variant_fields.get(&variant) else {
            self.errors.push(MirError::unsupported(
                span,
                "variant payload field metadata missing at MIR lowering",
            ));
            return MirAggregateFields::Ordered(args.into_iter().map(MirAggregateItem::Operand).collect());
        };
        if field_names.len() != args.len() {
            self.errors.push(MirError::unsupported(
                span,
                format!(
                    "variant payload arity mismatch: expected {} fields {}, got {} argument{}",
                    field_names.len(),
                    field_names
                        .iter()
                        .map(|s| format!("{s:?}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    args.len(),
                    if args.len() == 1 { "" } else { "s" },
                ),
            ));
            return MirAggregateFields::Ordered(args.into_iter().map(MirAggregateItem::Operand).collect());
        }
        MirAggregateFields::Named(
            field_names
                .iter()
                .copied()
                .zip(args)
                .map(|(name, value)| MirNamedOperand { name, value })
                .collect(),
        )
    }

    /// Allocate a function-wide value counter; validation still limits operand uses to the defining
    /// block.
    fn new_value(&mut self, kind: MirValueKind, ty: MirType, span: Span) -> MirValue {
        let id = MirValueId(self.next_value);
        self.next_value += 1;
        MirValue { id, kind, ty, span }
    }

    /// Allocate a dense temporary slot and register resource-bearing types with active cleanup
    /// scopes.
    fn push_temp(&mut self, ty: MirType, span: Span) -> MirTempId {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirTempId is u32 by design; lowered temp count is bounded by u32::MAX"
        )]
        let id = MirTempId(self.temps.len() as u32);
        self.temps.push(MirTemp { id, ty, span });
        self.record_resource_temp(id, ty);
        id
    }

    /// Open the lexical resource scope of one HIR block.
    fn begin_resource_scope(&mut self) {
        self.resource_scopes.push(ResourceScope::default());
    }

    /// Current lexical resource-scope depth. Handler and loop-control edges rebalance to the depth
    /// they captured on entry.
    fn resource_scope_depth(&self) -> usize {
        self.resource_scopes.len()
    }

    /// Record owned-resource locals in the innermost lexical scope and active handler, avoiding
    /// duplicate release records.
    fn record_resource_local(&mut self, def_id: DefId) {
        let Some((ty, local)) = self
            .bindings
            .get(&def_id)
            .map(|binding| (binding.ty, binding.local))
        else {
            return;
        };
        if !self.mir_type_bears_resource(ty) {
            return;
        }
        if let Some(scope) = self.resource_scopes.last_mut()
            && !scope.locals.contains(&local)
        {
            scope.locals.push(local);
        }
        if let Some(handler) = self.handlers.last_mut()
            && !handler.resource_locals.contains(&local)
        {
            handler.resource_locals.push(local);
        }
    }

    /// Record resource-bearing temps with lexical and error cleanup owners at allocation time.
    fn record_resource_temp(&mut self, temp: MirTempId, ty: MirType) {
        if !self.mir_type_bears_resource(ty) {
            return;
        }
        if let Some(scope) = self.resource_scopes.last_mut()
            && !scope.temps.contains(&temp)
        {
            scope.temps.push(temp);
        }
        if let Some(handler) = self.handlers.last_mut()
            && !handler.resource_temps.contains(&temp)
        {
            handler.resource_temps.push(temp);
        }
    }

    /// Release exited scopes deeper than `depth`, innermost first, for nonlocal control edges.
    fn release_inner_resource_scopes(&mut self, depth: usize, span: Span) {
        while self.resource_scopes.len() > depth {
            let Some(scope) = self.resource_scopes.pop() else {
                break;
            };
            self.emit_scope_release(&scope, span);
        }
    }

    /// Emit releases for scopes exited by an alternate edge while preserving the builder's normal
    /// path stack. Trap error blocks are separate CFG paths, so they must not pop lexical state.
    fn emit_inner_resource_scope_releases(&mut self, depth: usize, span: Span) {
        let scopes = self
            .resource_scopes
            .get(depth..)
            .unwrap_or_default()
            .to_vec();
        for scope in scopes.iter().rev() {
            self.emit_scope_release(scope, span);
        }
    }

    /// Rebalance the scope stack to `depth` without emitting releases: the handler's own records
    /// already cover these resources on the catch edge.
    fn drop_inner_resource_scopes(&mut self, depth: usize) {
        while self.resource_scopes.len() > depth {
            self.resource_scopes.pop();
        }
    }

    /// Emit reverse-order storage releases only on an open frontier; sealed exits use their own
    /// cleanup or frame teardown.
    fn emit_scope_release(&mut self, scope: &ResourceScope, span: Span) {
        if !self.current_is_open() {
            return;
        }
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        for temp in scope.temps.iter().rev() {
            self.runtime_call_to_place(
                None,
                MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                vec![MirOperand::Temp(*temp)],
                vacuum,
                span,
            );
        }
        for local in scope.locals.iter().rev() {
            self.runtime_call_to_place(
                None,
                MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                vec![MirOperand::Place(MirPlace::local(*local))],
                vacuum,
                span,
            );
        }
    }

    /// Release handler temps/locals before catch reads the error, then discard scope records
    /// without a second release.
    fn release_handler_resources(&mut self, handler: &HandlerContext, resource_depth: usize, span: Span) {
        if self.current_is_open() {
            let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
            for temp in handler.resource_temps.iter().rev() {
                self.runtime_call_to_place(
                    None,
                    MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                    vec![MirOperand::Temp(*temp)],
                    vacuum,
                    span,
                );
            }
            for local in handler.resource_locals.iter().rev() {
                self.runtime_call_to_place(
                    None,
                    MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                    vec![MirOperand::Place(MirPlace::local(*local))],
                    vacuum,
                    span,
                );
            }
        }
        self.drop_inner_resource_scopes(resource_depth);
    }

    /// Whether a MIR storage type owns a native resource that lexical-scope cleanup must release.
    /// Results are memoized for the full body, so repeated locals/temps and shared type subgraphs
    /// are classified in time linear in the reachable type graph.
    fn mir_type_bears_resource(&mut self, ty: MirType) -> bool {
        let mut visiting = std::mem::take(&mut self.resource_type_visiting);
        let bears = self.type_id_bears_resource(ty.semantic_id(), &mut visiting);
        visiting.clear();
        self.resource_type_visiting = visiting;
        bears
    }

    /// Recursively classify owned fields/containers and applied nominal fields. A cycle or
    /// unresolved generic field fails open: an unnecessary release is a runtime no-op, while
    /// returning false could leak a resource hidden behind incomplete metadata.
    fn type_id_bears_resource(&mut self, ty: TypeId, visiting: &mut FxHashSet<TypeId>) -> bool {
        if let Some(bears) = self.resource_type_cache.get(&ty) {
            return *bears;
        }
        // Recursive nominal cycles are conservatively resource-bearing. This also makes the answer
        // independent of which member of a recursive component was queried first.
        if !visiting.insert(ty) {
            return true;
        }

        let kind = self.types.get(ty).clone();
        let bears = match kind {
            Type::Alias(_, target) => self.type_id_bears_resource(target, visiting),
            Type::Struct(def) => {
                if self.is_native_resource_def(def) {
                    true
                } else if let Some(fields) = self.context.struct_field_types.get(&def) {
                    let fields = fields.values().copied().collect();
                    self.resource_fields_bear_resource(fields, None, &[], visiting)
                } else {
                    true
                }
            }
            Type::Enum(def) => match self.context.enum_variants.get(&def).cloned() {
                Some(variants) => match self.enum_storage_field_types(&variants) {
                    Some(fields) => self.resource_fields_bear_resource(fields, None, &[], visiting),
                    None => true,
                },
                None => true,
            },
            Type::Applied(base, args) => {
                let nominal = match self.normalized_type(base).clone() {
                    Type::Struct(def) if self.is_native_resource_def(def) => true,
                    Type::Struct(def) => {
                        let fields = self
                            .context
                            .struct_field_types
                            .get(&def)
                            .map(|fields| fields.values().copied().collect());
                        match fields {
                            Some(fields) => self.resource_fields_bear_resource(
                                fields,
                                self.context.struct_type_params.get(&def).cloned(),
                                &args,
                                visiting,
                            ),
                            None => true,
                        }
                    }
                    Type::Enum(def) => {
                        let variants = self.context.enum_variants.get(&def).cloned();
                        match variants {
                            Some(variants) => match self.enum_storage_field_types(&variants) {
                                Some(fields) => self.resource_fields_bear_resource(
                                    fields,
                                    self.context.enum_type_params.get(&def).cloned(),
                                    &args,
                                    visiting,
                                ),
                                None => true,
                            },
                            None => true,
                        }
                    }
                    Type::Interface(_) => true,
                    _ => false,
                };
                nominal
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(arg) => self.type_id_bears_resource(*arg, visiting),
                        radix_types::AppliedArg::Size(_) => false,
                    })
            }
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Queue(element)
            | Type::BoundedQueue { element, .. }
            | Type::Stack(element)
            | Type::BoundedStack { element, .. }
            | Type::Set(element)
            | Type::Option(element)
            | Type::Cursor(element)
            | Type::Promissum(element)
            | Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Sparsa(element, _) => self.type_id_bears_resource(element, visiting),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.type_id_bears_resource(key, visiting) || self.type_id_bears_resource(value, visiting)
            }
            Type::PromissumFailable(value, alternate) | Type::AsyncCursor(value, alternate) => {
                self.type_id_bears_resource(value, visiting) || self.type_id_bears_resource(alternate, visiting)
            }
            Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
                .into_iter()
                .any(|member| self.type_id_bears_resource(member, visiting)),
            Type::Record(fields) => fields
                .into_values()
                .any(|field| self.type_id_bears_resource(field, visiting)),
            // Generic parameters, opaque interfaces, and unresolved recovery types may carry a
            // resource at runtime; prefer a harmless extra release to a hidden resource leak.
            Type::Param(_)
            | Type::Interface(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Error => true,
            _ => false,
        };

        visiting.remove(&ty);
        self.resource_type_cache.insert(ty, bears);
        bears
    }

    /// Collect all enum payload types, failing open if a declared field lacks its type metadata.
    fn enum_storage_field_types(&self, variants: &[DefId]) -> Option<Vec<MirType>> {
        let mut fields = Vec::new();
        for variant in variants {
            let names = self.context.variant_fields.get(variant)?;
            for name in names {
                fields.push(*self.context.variant_field_tys.get(variant)?.get(name)?);
            }
        }
        Some(fields)
    }

    /// Classify field storage after applying a nominal's type arguments. Missing bindings or
    /// failed substitution are conservative rather than silently classifying a generic field false.
    fn resource_fields_bear_resource(
        &mut self,
        fields: Vec<MirType>,
        params: Option<Vec<Symbol>>,
        args: &[radix_types::AppliedArg],
        visiting: &mut FxHashSet<TypeId>,
    ) -> bool {
        let bindings = match params {
            Some(params) if params.len() == args.len() => {
                let mut bindings = MirGenericBindings::default();
                for (param, arg) in params.into_iter().zip(args) {
                    if let radix_types::AppliedArg::Type(arg) = arg {
                        bindings.insert(param, MirType::semantic(*arg));
                    }
                }
                Some(bindings)
            }
            None if args.is_empty() => Some(MirGenericBindings::default()),
            _ => None,
        };

        fields.into_iter().any(|field| {
            let Some(bindings) = bindings.as_ref() else {
                return true;
            };
            let Ok(instantiated) = instantiate_existing_generic_type(self.types, field, bindings, Span::default())
            else {
                return true;
            };
            self.type_id_bears_resource(instantiated.semantic_id(), visiting)
        })
    }

    fn is_native_resource_def(&self, def: DefId) -> bool {
        Some(def) == self.context.sermo_def || Some(def) == self.context.meus_def || Some(def) == self.context.tuus_def
    }

    /// Allocate an empty block with a dense function-local ID, without selecting it.
    ///
    /// The source span is also used if finalization supplies an `Unreachable` terminator. Preserve
    /// block-vector positions so the returned ID continues to identify this block.
    pub fn fresh_block(&mut self, span: Span) -> MirBlockId {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirBlockId is u32 by design; lowered block count is bounded by u32::MAX"
        )]
        let id = MirBlockId(self.blocks.len() as u32);
        self.blocks
            .push(OpenBlock { id, statements: Vec::new(), terminator: None, span });
        id
    }

    /// Select an allocated open block as the emission frontier.
    ///
    /// Selecting a terminated block clears the frontier without reopening it or reporting an error.
    ///
    /// # Panics
    /// Panics if `block` does not index this builder's current block vector.
    pub fn switch_to(&mut self, block: MirBlockId) {
        if self.block(block).terminator.is_some() {
            self.current = None;
            return;
        }
        self.current = Some(block);
    }

    /// Whether an emission frontier exists and its block has not been terminated.
    fn current_is_open(&self) -> bool {
        self.current
            .is_some_and(|id| self.block(id).terminator.is_none())
    }

    /// Never silently append after control flow ends: record a construction error and retain the
    /// sealed CFG.
    fn append_stmt(&mut self, stmt: MirStatement) {
        let Some(current) = self.current else {
            self.errors
                .push(MirError::unsupported(stmt.span, "statement after a MIR terminator"));
            return;
        };

        let block = self.block_mut(current);
        if block.terminator.is_some() {
            self.errors
                .push(MirError::unsupported(stmt.span, "statement after a MIR terminator"));
            self.current = None;
            return;
        }
        block.statements.push(stmt);
    }

    /// Seal exactly once and clear the frontier; false means a diagnostic was recorded instead.
    fn terminate_current(&mut self, kind: MirTerminatorKind, span: Span) -> bool {
        let Some(current) = self.current else {
            self.errors.push(MirError::unsupported(
                span,
                "terminator emitted after current MIR block was sealed",
            ));
            return false;
        };

        let block = self.block_mut(current);
        if block.terminator.is_some() {
            self.errors
                .push(MirError::unsupported(span, "duplicate MIR block terminator"));
            self.current = None;
            return false;
        }

        block.terminator = Some(MirTerminator { kind, span });
        self.current = None;
        self.last_terminated = Some(current);
        true
    }

    /// Optional fall-through edge: a sealed frontier is expected and produces no
    /// duplicate-terminator error.
    fn terminate_open_current(&mut self, kind: MirTerminatorKind, span: Span) -> bool {
        if !self.current_is_open() {
            return false;
        }
        self.terminate_current(kind, span)
    }

    /// Close an unused join/branch block without replacing an existing terminator or opening a new
    /// frontier.
    fn seal_unreachable(&mut self, block: MirBlockId, span: Span) {
        let open = self.block(block).terminator.is_none();
        if open {
            self.block_mut(block).terminator = Some(MirTerminator { kind: MirTerminatorKind::Unreachable, span });
        }
        if self.current == Some(block) {
            self.current = None;
        }
    }

    /// Drain construction blocks, giving unused/open blocks `Unreachable` rather than implicit
    /// fall-through.
    fn finish_blocks(&mut self) -> Vec<MirBlock> {
        self.blocks
            .drain(..)
            .map(|block| MirBlock {
                id: block.id,
                statements: block.statements,
                terminator: block
                    .terminator
                    .unwrap_or(MirTerminator { kind: MirTerminatorKind::Unreachable, span: block.span }),
                span: block.span,
            })
            .collect()
    }

    /// Dense construction-only indexing; IDs are positions here, unlike general MIR lookup.
    fn block(&self, id: MirBlockId) -> &OpenBlock {
        &self.blocks[id.0 as usize]
    }

    /// Mutable dense lookup; callers must preserve the allocation vector and supply an allocated
    /// ID.
    fn block_mut(&mut self, id: MirBlockId) -> &mut OpenBlock {
        &mut self.blocks[id.0 as usize]
    }

    /// Reserve the next dense local ID; callers must append its declaration before allocating
    /// another.
    fn next_local_id(&self) -> MirLocalId {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirLocalId is u32 by design; lowered local count is bounded by u32::MAX"
        )]
        MirLocalId(self.locals.len() as u32)
    }

    /// Require an analyzed expression type and record a missing-type error rather than infer it.
    fn expr_ty(&mut self, expr: &HirExpression) -> Option<MirType> {
        let Some(ty) = expr.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "expression"));
            return None;
        };
        Some(MirType::semantic(ty))
    }

    /// Use the enum payload type for variant construction; an optional destination wraps the value
    /// at the store.
    pub(super) fn variant_value_ty(&mut self, expr: &HirExpression) -> Option<MirType> {
        let ty = self.expr_ty(expr)?;
        Some(
            self.types
                .nullable_inner(ty.semantic_id())
                .map_or(ty, MirType::semantic),
        )
    }

    /// Test the canonical vacuum semantic ID; this is not alias normalization.
    fn is_vacuum(&self, ty: MirType) -> bool {
        ty.semantic_id() == self.types.primitive(Primitive::Vacuum)
    }

    /// Route matching tensor/vector/matrix operand families to shaped arithmetic rather than scalar
    /// MIR.
    fn is_addita_plus_operands(&self, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        let (Some(lhs_ty), Some(rhs_ty)) = (lhs.ty, rhs.ty) else {
            return false;
        };
        matches!(
            (
                self.normalized_type(self.types.peel_access_marker(lhs_ty).1),
                self.normalized_type(self.types.peel_access_marker(rhs_ty).1)
            ),
            (Type::Tensor(_, _), Type::Tensor(_, _))
                | (Type::Vector(_, _), Type::Vector(_, _))
                | (Type::Matrix(_, _), Type::Matrix(_, _))
        )
    }

    /// Join decimal comparisons before producing boolean results: result typing alone cannot convey
    /// operand scales. Preserve typed decimal operands on cross-family paths that do not use a
    /// join.
    fn lower_decimal_join_operands(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> Option<(MirOperand, MirOperand)> {
        let Some((lhs_ty, rhs_ty, target_ty)) = self.decimal_join_target(lhs, rhs) else {
            let (l, r) = (self.lower_expr_value(lhs)?, self.lower_expr_value(rhs)?);
            // A decimal beside a float compares by exact value; the runner reads the decimal's
            // scale from the operand's static type, so a constant operand is materialized into a
            // typed temp.
            let l = self.typed_decimal_operand(lhs, l)?;
            let r = self.typed_decimal_operand(rhs, r)?;
            return Some((l, r));
        };
        let (lhs_expr, rhs_expr) = (lhs, rhs);
        let lhs = self.lower_join_operand(lhs_expr, lhs_ty, target_ty)?;
        let rhs = self.lower_join_operand(rhs_expr, rhs_ty, target_ty)?;
        // An operand already at the join type is read as it is; type it too.
        let lhs = self.typed_decimal_operand(lhs_expr, lhs)?;
        let rhs = self.typed_decimal_operand(rhs_expr, rhs)?;
        Some((lhs, rhs))
    }

    /// Materialize untyped decimal constants/projected places so consumers can recover their static
    /// scale.
    fn typed_decimal_operand(&mut self, expr: &HirExpression, operand: MirOperand) -> Option<MirOperand> {
        // A projected place (`xs[0]`, `p.x`, `t[0]`) carries no type of its own either, so it is
        // read into a typed temp like a constant.
        let untyped = match &operand {
            MirOperand::Constant(_) => true,
            MirOperand::Place(place) => !place.projections.is_empty(),
            _ => false,
        };
        if !untyped {
            return Some(operand);
        }
        let ty = self.expr_ty(expr)?;
        let decimal = matches!(
            self.normalized_type(self.types.peel_access_marker(ty.semantic_id()).1),
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal()
        );
        Some(if decimal {
            self.assign_temp(MirValueKind::Operand(operand), ty, expr.span)
        } else {
            operand
        })
    }

    /// Choose a decimal join only for compatible peers; floats and nonconstant integers retain
    /// cross-family comparison.
    fn decimal_join_target(&mut self, lhs: &HirExpression, rhs: &HirExpression) -> Option<(MirType, MirType, TypeId)> {
        let lhs_ty = self.expr_ty(lhs)?;
        let rhs_ty = self.expr_ty(rhs)?;
        let lhs_semantic = self.types.peel_access_marker(lhs_ty.semantic_id()).1;
        let rhs_semantic = self.types.peel_access_marker(rhs_ty.semantic_id()).1;
        let lhs_width = match self.normalized_type(lhs_semantic) {
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal() => Some(*width),
            _ => None,
        };
        let rhs_width = match self.normalized_type(rhs_semantic) {
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal() => Some(*width),
            _ => None,
        };
        if lhs_width.is_none() && rhs_width.is_none() {
            return None;
        }
        // Keep nonconstant integer/decimal comparison exact; forcing a large integer into d64 could
        // trap.
        let plain_integer = |expr: &HirExpression, semantic: TypeId| {
            let ty = self.normalized_type(semantic);
            // `inf` beside a decimal is an exact cross-family comparison like any plain integer —
            // constant or not (joining it at `d64` would trap for a large value).
            if matches!(ty, Type::SizedNumeric(Primitive::Numerus, width) if width.is_unbounded()) {
                return true;
            }
            radix_semantic::passes::const_int_value(expr).is_none()
                && match ty {
                    Type::Primitive(Primitive::Numerus) => true,
                    Type::SizedNumeric(Primitive::Numerus, width) => width.integer_range().is_some(),
                    _ => false,
                }
        };
        if (lhs_width.is_some() && rhs_width.is_none() && plain_integer(rhs, rhs_semantic))
            || (rhs_width.is_some() && lhs_width.is_none() && plain_integer(lhs, lhs_semantic))
        {
            return None;
        }
        if matches!(
            self.normalized_type(lhs_semantic),
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) | Type::PolicyFloat(_, _)
        ) || matches!(
            self.normalized_type(rhs_semantic),
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) | Type::PolicyFloat(_, _)
        ) {
            return None;
        }
        // Reuse the analyzed d64 join: builders cannot intern types. Fall back to an operand type
        // for direct-HIR tests.
        let d64 = (0..self.types.type_count()).find_map(|index| {
            let index = u32::try_from(index).ok()?;
            let ty = TypeId(index);
            matches!(
                self.normalized_type(ty),
                Type::SizedNumeric(Primitive::Numerus, NumericWidth::D64)
            )
            .then_some(ty)
        });
        let target = d64.unwrap_or(match (lhs_width, rhs_width) {
            (Some(NumericWidth::D64), _) | (None, None) => lhs_semantic,
            (_, Some(NumericWidth::D64)) => rhs_semantic,
            (Some(_), _) => lhs_semantic,
            (_, Some(_)) => rhs_semantic,
        });
        Some((lhs_ty, rhs_ty, target))
    }

    /// Evaluate once and convert only when source and join types differ.
    fn lower_join_operand(
        &mut self,
        expr: &HirExpression,
        source_ty: MirType,
        target_ty: TypeId,
    ) -> Option<MirOperand> {
        let value = self.lower_expr_value(expr)?;
        if self.types.equals(source_ty.semantic_id(), target_ty) {
            return Some(value);
        }
        let target_ty = MirType::semantic(target_ty);
        Some(self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                struct_defaults: Vec::new(),
            }),
            vec![value],
            target_ty,
            expr.span,
        ))
    }

    /// Recognize list/queue/stack arithmetic when either operand belongs to that family, looking
    /// through aliases.
    fn is_lista_or_queue_stack_arithmetic_operand(&self, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        [lhs.ty, rhs.ty].into_iter().flatten().any(|ty| {
            matches!(
                self.normalized_type(ty),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Queue(_)
                    | Type::BoundedQueue { .. }
                    | Type::Stack(_)
                    | Type::BoundedStack { .. }
            )
        })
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
        HirExpressionKind::Si { .. } => "si before control-flow MIR lowering",
        HirExpressionKind::Discerne { .. } => "discerne before switch MIR lowering",
        HirExpressionKind::Loop(_) => "loop before control-flow MIR lowering",
        HirExpressionKind::Dum(_, _) => "dum before control-flow MIR lowering",
        HirExpressionKind::Itera { .. } => "itera before iterator MIR lowering",
        HirExpressionKind::IteraLockstep { .. } => {
            "lockstep itera before aligned-walk MIR lowering"
        }
        // Unreachable from the lowering dispatcher (the range product lowers through
        // `visit_itera_range_expr`); kept so this naming match stays exhaustive for any future
        // caller.
        HirExpressionKind::IteraRange { .. } => {
            "range-product itera before ordered-walk MIR lowering"
        }
        HirExpressionKind::Reduction { .. } => "reducta_not_lowered",
        HirExpressionKind::Scan { .. } => "scan_not_lowered",
        HirExpressionKind::Sort { .. } => "sort_expression_not_lowered",
        HirExpressionKind::Intervallum { .. } => "range expressions before range MIR lowering",
        HirExpressionKind::Array(_) => "array literals before aggregate MIR lowering",
        HirExpressionKind::Struct(_, _) => "struct literals before aggregate MIR lowering",
        HirExpressionKind::Tuple(..) => "tuple literals before aggregate MIR lowering",
        HirExpressionKind::Scribe(kind, _) => scribe_kind_name(*kind),
        HirExpressionKind::Scriptum(_, _) => "scriptum templates before format intrinsic MIR lowering",
        HirExpressionKind::Format { .. } => "¶ format before format intrinsic MIR lowering",
        HirExpressionKind::ReadLine(_) => "lege before input MIR lowering",
        HirExpressionKind::Praefixum(_) => "praefixum before compile-time MIR lowering",
        HirExpressionKind::Insere(_) => "insere before the post-typecheck embed fold",
        HirExpressionKind::Widen { .. } => "bounded-to-inf widening before conversion MIR lowering",
        HirExpressionKind::Adfirma(_, _) => "adfirma before assert intrinsic MIR lowering",
        HirExpressionKind::Panic(_) => "mori fatal flow",
        HirExpressionKind::Throw(_) => "iace error-flow",
        HirExpressionKind::Handled { .. } => "structured cape before local-handler MIR lowering",
        HirExpressionKind::Clausura(..) => "closure expression",
        HirExpressionKind::Cede(_) => "legacy context-dependent cede carrier",
        HirExpressionKind::Verte { .. } => "verte before conversion MIR lowering",
        HirExpressionKind::Conversio { .. } => "conversio before runtime conversion MIR lowering",
        HirExpressionKind::ConversioAssign { .. } => {
            "conversio-assign before conversion-directed assignment MIR lowering"
        }
        HirExpressionKind::Ad { .. } => "ad expression before stream conversation MIR lowering",
        HirExpressionKind::Ref(_, _) => "references before borrow-aware MIR lowering",
        HirExpressionKind::Deref(_) => "dereferences before borrow-aware MIR lowering",
        HirExpressionKind::Error => "error expressions",
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Vacua
        | HirExpressionKind::Binary(_, _, _)
        | HirExpressionKind::Unary(_, _)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::Assign(_, _)
        // Await/yield expression forms lower through their own dispatch arms (`async_surface.rs`);
        // they are unreachable here.
        | HirExpressionKind::Reddet(_)
        | HirExpressionKind::Tacebit(_)
        | HirExpressionKind::Yield(_)
        // CopyInto and SinkInto lower through their own visitor arms; they are unreachable on the
        // unsupported path.
        | HirExpressionKind::CopyInto { .. }
        | HirExpressionKind::SinkInto { .. }
        | HirExpressionKind::TypeCheck { .. } => "primitive expression",
    }
}

/// Name the diagnostic family for unsupported-expression reporting without rendering a localized
/// message.
fn scribe_kind_name(kind: HirScribeKind) -> &'static str {
    match kind {
        HirScribeKind::Nota => "nota before print/runtime intrinsic MIR lowering",
        HirScribeKind::Vide => "vide before print/runtime intrinsic MIR lowering",
        HirScribeKind::Mone => "mone before print/runtime intrinsic MIR lowering",
        HirScribeKind::Scribe => "scribe before print/runtime intrinsic MIR lowering",
    }
}
