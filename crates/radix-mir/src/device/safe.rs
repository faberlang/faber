//! Shared device lowerability classification over validated MIR and explicit device roles.
//!
//! The caller supplies a `ValidatedMir` program with its coherent type/layout/struct metadata and a
//! `MirDeviceContext` in the same ID namespaces. Only functions for which the context supplies a
//! role are visited. Host functions are outside this gate; an empty role context is therefore
//! capable without checking their bodies. Role extraction and launch selection live in `roles`,
//! while MIR well-formedness remains the validator's responsibility.
//!
//! For selected functions, this visitor accumulates ABI, layout, and policy gaps instead of
//! stopping at the first refusal. It recognizes supported structured CFGs, tensor recipes, and
//! narrowly identified lowering artifacts. Per-function analyses run before declaration/body
//! traversal so an artifact's declaration and its producer receive consistent treatment. The walk
//! covers stored blocks, including unreachable ones; it does not perform dead-code elimination.
//!
//! The name denotes a shared lowering subset, not Rust memory safety or a kernel safety-tier
//! analysis. Roles choose bodies; visibility, effective tier, and backend-refusal bits are not
//! consulted here. Most computations receive type and operand checks rather than an operation-level
//! target-capability check. Callers must carry all selected helper roles and enforce target policy.
//!
//! `Capable` means only that this shared gate found no gap, not that a target exists, can launch
//! the function, or implements every admitted recipe. Target-specific planning, ABI resolution, and
//! emission must still apply their own checks. Classification does not mutate MIR or its companion
//! tables, render diagnostics, access files, or launch tools; callers report gaps.

mod dead_artifact;
mod dead_const_copy;

use dead_artifact::{FoldArtifactSlots, dead_fold_artifact_slots, is_fold_artifact_type};
use dead_const_copy::{
    DeadConstCopySlots, dead_non_kernel_scalar_const_slots, is_non_kernel_scalar_layout,
};

use super::roles::MirDeviceContext;
use crate::device::result_aggregation::ResultAggregationSlots;
use crate::literal_indexed_access::{LiteralIndexedAccessPlan, MirSlot};
use crate::visit::MirVisitor;
use crate::{CapabilityGap, Lowerability};
use crate::{
    MirAggregate, MirAggregateKind, MirCollectionOp, MirConstant, MirDeviceViewElement,
    MirFunction, MirIntrinsic, MirLayoutKind, MirLayoutTable, MirLiftOp, MirLocal, MirOperand,
    MirParam, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirScalarLayout, MirStatement,
    MirStatementKind, MirTemp, MirTensorLocusLayout, MirTensorStorageLayout, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueKind, ValidatedMir,
};
use crate::{MirLocalId, MirStructField, MirStructLayout, resolve_struct_layout};
use handroll::FxHashMap;
use radix_types::MirMathFunction;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

// Stable gap categories let callers render localized diagnostics without matching prose.
const SLUG_ABI: &str = "missing-abi-fact";
const SLUG_LAYOUT: &str = "missing-layout-fact";
const SLUG_POLICY: &str = "target-policy-rejection";
// Register vectors and matrices have different limits from packed vector elements in views.
const DEVICE_VECTOR_MIN_WIDTH: u8 = 2;
const DEVICE_VECTOR_MAX_WIDTH: u8 = 16;
const DEVICE_MATRIX_MIN_DIM: u8 = 2;
const DEVICE_MATRIX_MAX_DIM: u8 = 4;

const SHAPE_UNRESOLVED_TYPE: &str = "unresolved type";
const SHAPE_DEVICE_VECTOR_SURROGATE: &str = "device vector surrogate requires explicit vector fact";
const SHAPE_DEVICE_NIHIL_VALUE: &str = "device nihil value";
const SHAPE_KERNEL_AGGREGATE_LAYOUT: &str = "kernel aggregate layout";
const SHAPE_KERNEL_OPAQUE_LAYOUT: &str = "kernel opaque layout";
const SHAPE_KERNEL_HOST_TENSOR_STORAGE: &str = "kernel tensor storage/locus requires device handle";
const SHAPE_KERNEL_SPARSE_STORAGE: &str = "kernel sparse tensor storage is not admitted";
const SHAPE_DEVICE_PLACE_PROJECTION: &str = "device place projection";
/// Policy shape for arithmetic on field-width `f16`, `i8`, or `u8` values. Narrow
/// loads/copies/conversions have separate admissions; arithmetic requires widening first.
pub(crate) const SHAPE_KERNEL_NARROW_ARITHMETIC: &str =
    "kernel narrow scalar arithmetic (convert the f16/i8/u8 field value first)";
const SHAPE_GENUS_PARAM: &str = "device genus parameter";
const SHAPE_GENUS_PARAM_MUTABLE: &str = "device genus parameter: mutable (read-only only)";
const SHAPE_GENUS_PARAM_WRITE: &str = "device genus parameter: field write";
const SHAPE_GENUS_PARAM_PROJECTION: &str =
    "device genus parameter: only a named field-chain read is admitted";
const SHAPE_GENUS_LOCAL_GENERIC: &str = "device genus local: generic";
const SHAPE_GENUS_LOCAL_OPAQUE: &str = "device genus local: opaque";
const SHAPE_GENUS_LOCAL_UNKNOWN_FIELDS: &str = "device genus local: unknown fields";
const SHAPE_GENUS_LOCAL_EMPTY: &str = "device genus local: empty genus";
const SHAPE_GENUS_LOCAL_NESTED: &str = "device genus local: nested genus field";
const SHAPE_ASYNC_GENERATOR_DEVICE_FN: &str = "async/generator device function";
const SHAPE_DEVICE_MULTI_BLOCK_CFG: &str = "device multi-block control flow";
/// Whether a Lane-parameter function has a region tree without duplicated shared tails. A rejected
/// CFG gains no lane-form allowance.
fn is_structurizable_lane_form(function: &MirFunction) -> bool {
    function
        .params
        .iter()
        .any(|param| param.mode == crate::MirParamMode::Lane)
        && crate::structurize::structurize(function).is_ok()
}

/// Whether the shared single-lane ABI predicate and tail-duplicating structurizer both succeed.
/// This permits sequential lane control flow and scalar casts, but not lane-only struct admissions.
fn is_structurizable_single_lane(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> bool {
    crate::MirKernelSignature::is_single_lane_form(function, validation)
        && crate::structurize::structurize_duplicating_tails(function).is_ok()
}

/// Collect term and grouping-helper function IDs referenced by reduction and scan runtime calls.
///
/// The operand layouts encode captures followed by function constants. These helpers execute in a
/// lane region despite lacking a Lane parameter, so a structurizable helper may use lane
/// allowances. All program bodies are scanned, even ones without a device role; discovery does not
/// itself add a role. Arithmetic overflow, truncated operand groups, and non-function operands
/// yield no ID at that position rather than an error. Structural validation and later consumers own
/// malformed calls.
fn reduction_term_functions(
    program: &crate::MirProgram,
) -> handroll::FxHashSet<crate::MirFunctionId> {
    let mut terms = handroll::FxHashSet::default();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall {
                    call:
                        MirRuntimeCall {
                            intrinsic: MirIntrinsic::FilumReduce(thread),
                            args,
                            ..
                        },
                    ..
                } = &statement.kind
                else {
                    continue;
                };
                let Some(group_operands) = group_operand_count(thread) else {
                    continue;
                };
                let Some(group_start) = args.len().checked_sub(group_operands) else {
                    continue;
                };
                // Grouping operands are a suffix; a reduction term function, when present, precedes
                // it. Capture counts locate helpers without guessing from symbol names.
                if thread.term_captures.is_some()
                    && let Some(position) = group_start.checked_sub(1)
                    && let Some(MirOperand::Constant(MirConstant::Function(term))) =
                        args.get(position)
                {
                    terms.insert(*term);
                }
                if let Some(group) = &thread.group {
                    let mut position = group_start;
                    for key in &group.keys {
                        let Some(function_position) = position.checked_add(key.captures as usize)
                        else {
                            continue;
                        };
                        if let Some(MirOperand::Constant(MirConstant::Function(helper))) =
                            args.get(function_position)
                        {
                            terms.insert(*helper);
                        }
                        position = match function_position.checked_add(1) {
                            Some(position) => position,
                            None => continue,
                        };
                    }
                }
            }
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall {
                    call:
                        MirRuntimeCall {
                            intrinsic: MirIntrinsic::Scan(scan),
                            args,
                            ..
                        },
                    ..
                } = &statement.kind
                else {
                    continue;
                };
                let group_operands = scan.group.as_ref().map_or(Some(0), |group| {
                    group.axes.iter().try_fold(0_usize, |count, axis| {
                        count.checked_add(usize::try_from(axis.captures).ok()?.checked_add(1)?)
                    })
                });
                let Some(group_operands) = group_operands else {
                    continue;
                };
                let Some(group_start) = args.len().checked_sub(group_operands) else {
                    continue;
                };
                let Ok(term_captures) = usize::try_from(scan.term_captures) else {
                    continue;
                };
                // A scan's initial operand and term captures precede its term function constant.
                let Some(term_position) = 1_usize.checked_add(term_captures) else {
                    continue;
                };
                if term_position < group_start
                    && let Some(MirOperand::Constant(MirConstant::Function(term))) =
                        args.get(term_position)
                {
                    terms.insert(*term);
                }
                if let Some(group) = &scan.group {
                    let mut position = group_start;
                    for axis in &group.axes {
                        let Ok(captures) = usize::try_from(axis.captures) else {
                            continue;
                        };
                        let Some(function_position) = position.checked_add(captures) else {
                            continue;
                        };
                        if let Some(MirOperand::Constant(MirConstant::Function(helper))) =
                            args.get(function_position)
                        {
                            terms.insert(*helper);
                        }
                        position = match function_position.checked_add(1) {
                            Some(position) => position,
                            None => continue,
                        };
                    }
                }
            }
        }
    }
    terms
}

/// Count each reduction key's captures plus its function operand with checked arithmetic. `Some(0)`
/// means no grouping; `None` means a capture count cannot fit or the sum overflowed.
fn group_operand_count(thread: &crate::MirFilumReduceOp) -> Option<usize> {
    thread.group.as_ref().map_or(Some(0), |group| {
        group.keys.iter().try_fold(0_usize, |count, key| {
            count.checked_add(usize::try_from(key.captures).ok()?.checked_add(1)?)
        })
    })
}

const SHAPE_FAILABLE_DEVICE_FN: &str = "failable device function";
const SHAPE_DEVICE_FUNCTION_CALL: &str = "device function call";
const SHAPE_KERNEL_RUNTIME_CALL: &str = "kernel runtime call";
const SHAPE_KERNEL_AGGREGATE_CONSTRUCT: &str = "kernel aggregate construct";
const SHAPE_KERNEL_TENSOR_VIEW_OP: &str =
    "kernel tensor view operation requires explicit materialize";
const SHAPE_TRY_CALL: &str = "try_call";
const SHAPE_RETURN_ERROR_DEVICE_TERMINATOR: &str = "return_error device terminator";

/// Name a rejected collection operation, or return `conversion` for conversions. The empty string
/// means retain the generic runtime-call shape for another intrinsic family.
fn runtime_call_op_name(intrinsic: &MirIntrinsic) -> String {
    match intrinsic {
        // The binary tensor lifts have no device form: name the function so the
        // refusal reads `kernel runtime call tensor hypot`, not the variant Debug.
        MirIntrinsic::Collection(MirCollectionOp::TensorMath2(function)) => {
            format!("tensor {}", function.name())
        }
        MirIntrinsic::Collection(op) => format!("{op:?}"),
        MirIntrinsic::Convert(_) => "conversio".to_owned(),
        _ => String::new(),
    }
}

/// Classify selected device bodies using device-resident tensor-view layout requirements.
///
/// `device` must describe the same program and ID namespaces as `validated`; the context is not
/// validated here. All functions with any role, including composition fragments, are checked.
/// With no matching roles, returns `Lowerability::Capable` without inspecting body lowerability;
/// this does not establish that the role table is complete. Function walks do not follow calls.
/// Returns `Lowerability::Capable` if no shared gap is found, otherwise `Lowerability::Rejected`
/// with gaps in visitor discovery order. Gaps are not deduplicated and have no source-span payload.
/// This is an in-memory query, not an emission or execution proof; target-specific checks remain.
#[must_use]
pub fn classify_device_safe(
    validated: &ValidatedMir<'_>,
    device: &MirDeviceContext,
) -> Lowerability {
    let mut classifier = DeviceSafeClassifier::new(validated.validation(), device);
    classifier.reduction_terms = reduction_term_functions(validated.program());
    classifier.visit_program(validated.program());
    classifier.finish()
}

/// Classify selected bodies while permitting host-owned tensors at a target-entry boundary.
///
/// Uses the same role/context contract and gap result as [`classify_device_safe`], but a tensor
/// view with host-owned storage and host locus bypasses the normal density, rank, and element
/// checks. This relaxation applies to every such layout checked in selected bodies, not just
/// parameters; it neither transfers storage nor proves a launch ABI. Sparse views are still refused
/// first. Despite the entry-oriented layout policy, selection still uses any carried role, not
/// visibility or `entry_role`. Callers must enforce the target's entry contract and device
/// materialization requirements.
#[must_use]
pub fn classify_device_safe_for_target_entry(
    validated: &ValidatedMir<'_>,
    device: &MirDeviceContext,
) -> Lowerability {
    let mut classifier = DeviceSafeClassifier::new(validated.validation(), device);
    classifier.allow_host_owned_tensor_entry = true;
    classifier.reduction_terms = reduction_term_functions(validated.program());
    classifier.visit_program(validated.program());
    classifier.finish()
}

/// Visitor state for one classification run, borrowing validation facts without modifying them.
/// Per-function caches are rebuilt before walking that function; only the accumulated gaps and
/// program-wide helper set persist across selected bodies. Function walks do not recurse into
/// callees.
struct DeviceSafeClassifier<'a> {
    /// Validation context and arenas from the same proof token being classified.
    validation: &'a MirValidationContext<'a>,
    /// Semantic arena borrowed from `validation`; IDs are never resolved in a fresh arena.
    types: &'a TypeTable,
    /// Physical facts from the same context, including explicit vector and view representations.
    layouts: &'a MirLayoutTable,
    /// Caller-supplied selection and metadata; not inferred from shader stage or source presence.
    device: &'a MirDeviceContext,
    /// Whether the current function has any explicit or definition-derived device role.
    in_device_function: bool,
    /// A structurizable Lane body or discovered reduction/scan helper with a usable region tree.
    /// Controls wide scalars, struct values, and lane-specific projection/conversion admissions.
    in_lane_form_function: bool,
    /// A structurizable sequential single-lane body; does not enable lane-only struct handling.
    in_single_lane_function: bool,
    /// Program-wide term and grouping helpers found by `reduction_term_functions`.
    reduction_terms: handroll::FxHashSet<crate::MirFunctionId>,
    /// Resolved, non-`MutRef` struct parameters keyed by this function's local IDs. Their layout
    /// permits direct field reads, not whole-struct reads or writes.
    genus_params: FxHashMap<MirLocalId, MirStructLayout>,
    /// Live-field summaries for `Type::Struct` parameters in lane form, supporting both
    /// tensor-field buffers (`let` and `mut`) and packed uniform fields with dead-field stripping.
    class_param_uses: FxHashMap<MirLocalId, crate::class_param::ClassParamUse>,
    /// Resolved, non-`MutRef` structural-record parameters keyed by local IDs, mirroring
    /// `genus_params`. Their layout permits named field-chain reads through nested records;
    /// missing rows mean the parameter was refused or is `MutRef`, not admission.
    record_params: FxHashMap<MirLocalId, MirStructLayout>,
    /// Non-`MutRef` record-element view parameters with resolved record layouts. Used to admit
    /// indexed field projections and identify narrow field operands.
    record_view_params: FxHashMap<MirLocalId, MirStructLayout>,
    /// Declared `f16`, `i8`, and `u8` slots, used to refuse unary/binary arithmetic on narrow
    /// values. This tracks slots and field operands, not a value-ID def-use graph.
    narrow_locals: handroll::FxHashSet<MirLocalId>,
    /// Temporary-namespace counterpart of `narrow_locals`, rebuilt for each selected function.
    narrow_temps: handroll::FxHashSet<crate::MirTempId>,
    /// Whether the tail-duplicating structurizer gives this body a structured region tree, so
    /// every reachable Goto/Branch/Unreachable edge has a lowering. Recomputed per body, so one
    /// function's structured-CFG allowance never leaks into another.
    structurized_cfg: bool,
    /// Run-wide layout relaxation selected only by the target-entry classifier.
    allow_host_owned_tensor_entry: bool,
    /// Tuple carriers recognized by `kernel_decomposition` as output-set result aggregation. This
    /// is a per-function slot exception, never a blanket allowance for a source definition.
    result_aggregation_slots: ResultAggregationSlots,
    /// Unread array/tensor declarations from `dead_artifact`; producer checks decide which
    /// assignments or constructs also bypass value/aggregate traversal.
    dead_fold_artifact_slots: FoldArtifactSlots,
    /// Unread scalar declarations from `dead_const_copy`. An assignment still needs the stricter
    /// constant-only, unprojected, non-result-slot test before its value check is bypassed.
    dead_const_copy_slots: DeadConstCopySlots,
    /// Proven constant index carriers, get-result carriers, and output coverage for this function.
    /// `None` means the shared analysis found no complete plan, so ordinary runtime-call refusal
    /// applies.
    literal_indexed_access: Option<LiteralIndexedAccessPlan>,
    /// Slots holding text payloads when `abi::throw_sites` recognizes every throw as constant text.
    /// `Some`, including an empty vector, permits the text error channel and its throw terminators;
    /// `None` means no text error channel or an unrecognized throw and grants no such allowance.
    throw_slots: Option<Vec<MirPlaceBase>>,
    /// Collected refusals in discovery order, without deduplication.
    gaps: Vec<CapabilityGap>,
}

impl<'a> DeviceSafeClassifier<'a> {
    /// Start a strict run with no per-function allowances; entry relaxation is opt-in.
    fn new(validation: &'a MirValidationContext<'a>, device: &'a MirDeviceContext) -> Self {
        Self {
            validation,
            types: validation.types.as_table(),
            layouts: &validation.layouts,
            device,
            in_device_function: false,
            in_lane_form_function: false,
            in_single_lane_function: false,
            reduction_terms: handroll::FxHashSet::default(),
            genus_params: FxHashMap::default(),
            class_param_uses: FxHashMap::default(),
            record_params: FxHashMap::default(),
            record_view_params: FxHashMap::default(),
            narrow_locals: handroll::FxHashSet::default(),
            narrow_temps: handroll::FxHashSet::default(),
            structurized_cfg: false,
            allow_host_owned_tensor_entry: false,
            result_aggregation_slots: ResultAggregationSlots::default(),
            dead_fold_artifact_slots: FoldArtifactSlots::default(),
            dead_const_copy_slots: DeadConstCopySlots::default(),
            literal_indexed_access: None,
            throw_slots: None,
            gaps: Vec::new(),
        }
    }

    /// Consume accumulated gaps; the empty list is the sole condition for shared-gate capability.
    fn finish(self) -> Lowerability {
        if self.gaps.is_empty() {
            Lowerability::Capable
        } else {
            Lowerability::Rejected(self.gaps)
        }
    }

    /// Record a missing or unsupported physical representation fact with the stable layout slug.
    fn record_layout(&mut self, shape: impl Into<String>) {
        self.gaps.push(CapabilityGap::MissingLayoutFact {
            shape: shape.into(),
            slug: SLUG_LAYOUT,
        });
    }

    /// Record a shape whose call/error convention is outside the shared device ABI.
    fn record_abi(&mut self, shape: impl Into<String>) {
        self.gaps.push(CapabilityGap::MissingAbiFact {
            shape: shape.into(),
            slug: SLUG_ABI,
        });
    }

    /// Record a recognized MIR shape excluded by shared device policy.
    fn record_policy(&mut self, shape: impl Into<String>) {
        self.gaps.push(CapabilityGap::TargetPolicyRejection {
            shape: shape.into(),
            slug: SLUG_POLICY,
        });
    }

    /// Recognize two-argument numeric minimum/maximum calls for lane-form admission. Checks the
    /// return's semantic scalar family, leaving argument typing to prior MIR validation.
    fn is_scalar_extremum(&self, call: &MirRuntimeCall) -> bool {
        matches!(
            call.intrinsic,
            MirIntrinsic::Collection(MirCollectionOp::Minimum | MirCollectionOp::Maximum)
        ) && call.args.len() == 2
            && matches!(
                self.types.get(call.return_ty.semantic_id()),
                Type::Primitive(Primitive::Numerus | Primitive::Fractus)
                    | Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _)
            )
    }

    /// Recognize one-argument `d64`-to-`d64` conversions with no recovery or extra parameters.
    /// These represent the rounding/range-check conversion used for stores. This predicate does not
    /// require a store-site field; the conversion and target emitter retain that responsibility.
    fn is_d64_store_conversion(&self, call: &MirRuntimeCall) -> bool {
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return false;
        };
        conversion.recovery.is_none()
            && conversion.params.is_empty()
            && call.args.len() == 1
            && crate::is_d64_type(conversion.source_ty, self.types)
            && crate::is_d64_type(conversion.target_ty, self.types)
    }

    /// Recognize plain scalar conversions with one argument, no store site, recovery, or
    /// parameters. Bits values are admitted here so target emitters can validate their supported
    /// reinterpretation pairs; this shared predicate does not guarantee a target supports the pair.
    fn is_plain_scalar_conversion(&self, call: &MirRuntimeCall) -> bool {
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return false;
        };
        let is_scalar = |ty: MirType| {
            matches!(
                self.types.get(ty.semantic_id()),
                Type::Primitive(Primitive::Numerus | Primitive::Fractus)
                    | Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _)
                    | Type::Bits(_)
                    | Type::Words { .. }
                    | Type::Pages { .. }
            )
        };
        conversion.store.is_none()
            && conversion.recovery.is_none()
            && conversion.params.is_empty()
            && call.args.len() == 1
            && is_scalar(conversion.source_ty)
            && is_scalar(conversion.target_ty)
    }

    /// Recognize a `d64`-to-integer conversion: the authored rounding hint
    /// (`via`) rides the parameters and an inline recovery is optional. The
    /// target emitter owns the rounding and the target width range check,
    /// and refuses widths it cannot carry by name.
    fn is_d64_int_conversion(&self, call: &MirRuntimeCall) -> bool {
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return false;
        };
        call.args.len() == 1
            && crate::is_d64_type(conversion.source_ty, self.types)
            && !crate::is_d64_type(conversion.target_ty, self.types)
            && matches!(
                self.types.get(conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _)
            )
    }

    /// Classify semantic value families before checking their physical layouts. Unresolved types
    /// produce layout gaps; host-only and unhandled aggregate families produce policy gaps.
    /// Lane-local structs use field-wise value checks rather than the parameter memory-layout law.
    fn check_device_type(&mut self, ty: MirType) {
        let semantic = self.types.get(ty.semantic_id()).clone();
        match semantic {
            Type::Primitive(Primitive::Bivalens | Primitive::Vacuum | Primitive::Numquam)
            | Type::SizedNumeric(Primitive::Fractus, _)
            | Type::Alias(_, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Bits(_)
            | Type::Words { .. }
            | Type::Pages { .. }
            | Type::Complex(_)
            | Type::Atomic(_)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _) => self.check_device_layout(ty),
            Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Error => {
                self.record_layout(SHAPE_UNRESOLVED_TYPE);
            }
            Type::TensorEdgePolicy(_) => {
                self.record_policy("tensor edge-policy marker is not a runtime value type");
            }
            Type::Primitive(Primitive::Numerus | Primitive::Fractus)
            | Type::SizedNumeric(Primitive::Numerus, _) => {
                self.check_device_layout(ty);
            }
            // These runtime families lack a shared device lowering, including policy-bearing
            // numeric cells. A plausible scalar layout must not silently admit host semantics.
            Type::Primitive(
                Primitive::Textus
                | Primitive::Ascii
                | Primitive::Littera
                | Primitive::Octeti
                | Primitive::Regex
                | Primitive::Match
                | Primitive::Json
                | Primitive::Valor
                | Primitive::Ignotum
                | Primitive::Instans,
            )
            | Type::SizedInstans(_)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedNumeric(_, _) => {
                self.record_policy(format!("device host value type {semantic:?}"));
            }
            Type::Array(inner) if self.is_vector_surrogate_element(inner) => {
                self.record_policy(SHAPE_DEVICE_VECTOR_SURROGATE);
            }
            // Local structs are scalarized values; ABI parameter layout restrictions do not apply.
            Type::Struct(_) if self.in_lane_form_function => {
                self.check_genus_local_type(ty);
            }
            // Structural records are lane-form aggregates too: the shared resolver is the
            // whole check, and a refusal keeps its named reason. Outside lane form the
            // aggregate refusal below still applies, and record returns are refused by name
            // before this arm is ever reached.
            Type::Record(_) if self.in_lane_form_function => {
                if let Err(refusal) = resolve_struct_layout(ty, self.validation) {
                    self.record_layout(format!("kernel record layout: {}", refusal.reason()));
                }
            }
            Type::Array(_)
            | Type::Tuple(_)
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promissum(_)
            | Type::PromissumFailable(_, _)
            | Type::AsyncCursor(_, _)
            | Type::Cursor(_)
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::Sparsa(_, _)
            | Type::Intervallum(..)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Func(_)
            | Type::Applied(_, _)
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. }
            | Type::BoundedTextus { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedOcteti { .. }
            | Type::SymbolicFloat { .. }
            | Type::Struct(_) => {
                self.record_policy(format!("device aggregate value type {semantic:?}"));
            }
            Type::Primitive(Primitive::Nihil) => self.record_policy(SHAPE_DEVICE_NIHIL_VALUE),
        }
    }

    /// Check an already admitted semantic type against the carried physical representation.
    /// `f16`, `bf16`, `f32`, `f64`, `i32`, `u32`, and `bool` scalars pass without a CFG allowance,
    /// as do void and never layouts. `i64`, `u64`, and `d64` additionally require a structurizable
    /// lane or single-lane form. `i8` and `u8` require lane form with at least one resolved
    /// struct/record-view parameter. Other scalars remain layout gaps. Register vectors, matrices,
    /// and device views have separate bounds; atomic values, aggregates, and opaque layouts remain
    /// explicit gaps. None of these checks asserts native target support.
    fn check_device_layout(&mut self, ty: MirType) {
        match self.layouts.layout_for_type(ty) {
            Ok(layout) => match layout.kind {
                MirLayoutKind::Scalar(
                    MirScalarLayout::F16
                    | MirScalarLayout::Bf16
                    | MirScalarLayout::F32
                    | MirScalarLayout::F64
                    | MirScalarLayout::I32
                    | MirScalarLayout::U32
                    | MirScalarLayout::Bool,
                )
                | MirLayoutKind::Void
                | MirLayoutKind::Never => {}
                MirLayoutKind::Scalar(
                    MirScalarLayout::I64 | MirScalarLayout::U64 | MirScalarLayout::D64,
                ) if self.in_lane_form_function || self.in_single_lane_function => {}
                // Narrow field loads can be moved and converted, but check_narrow_arithmetic
                // separately forbids computing at their storage width. Target-native load support
                // is checked later.
                MirLayoutKind::Scalar(MirScalarLayout::I8 | MirScalarLayout::U8)
                    if self.in_lane_form_function
                        && (!self.record_view_params.is_empty()
                            || !self.genus_params.is_empty()) => {}
                // Name every unhandled scalar, including arbitrary-precision values, rather than
                // guessing an emulated representation.
                MirLayoutKind::Scalar(scalar) => {
                    self.record_layout(format!("kernel scalar layout {}", scalar.spelling()));
                }
                MirLayoutKind::Aggregate(_) => {
                    self.record_layout(SHAPE_KERNEL_AGGREGATE_LAYOUT);
                }
                MirLayoutKind::DeviceView(view) => self.check_device_view(view),
                MirLayoutKind::DeviceVector(vector) => {
                    if vector.width < DEVICE_VECTOR_MIN_WIDTH
                        || vector.width > DEVICE_VECTOR_MAX_WIDTH
                    {
                        self.record_layout(format!("kernel vector width {}", vector.width));
                    } else if !is_device_vector_element(vector.element) {
                        self.record_layout(format!(
                            "kernel vector element {}",
                            vector.element.spelling()
                        ));
                    }
                }
                MirLayoutKind::DeviceMatrix(matrix) => {
                    if matrix.rows < DEVICE_MATRIX_MIN_DIM
                        || matrix.rows > DEVICE_MATRIX_MAX_DIM
                        || matrix.columns < DEVICE_MATRIX_MIN_DIM
                        || matrix.columns > DEVICE_MATRIX_MAX_DIM
                    {
                        self.record_layout(format!(
                            "kernel matrix {}x{}",
                            matrix.rows, matrix.columns
                        ));
                    } else if !is_device_matrix_element(matrix.element) {
                        self.record_layout(format!(
                            "kernel matrix element {}",
                            matrix.element.spelling()
                        ));
                    }
                }
                MirLayoutKind::Atomic(atomic) => {
                    self.record_policy(format!(
                        "kernel atomic value type {}",
                        atomic.element.spelling()
                    ));
                }
                MirLayoutKind::PackedNumeric(packed) => {
                    self.record_policy(packed.unsupported_execution_issue());
                }
                MirLayoutKind::OpaqueHandle => {
                    self.record_layout(SHAPE_KERNEL_OPAQUE_LAYOUT);
                }
            },
            Err(error) => self.record_layout(error.message),
        }
    }

    /// Check storage/locus before the dense rank-one device-view representation. Host-owned entry
    /// relaxation returns before rank, density, or element checks. Device handles require zero
    /// offset and contiguous row-major storage; native `f64` is admitted as an eight-byte element,
    /// and record elements use the struct resolver.
    fn check_device_view(&mut self, view: crate::MirDeviceViewLayout) {
        // Sparse storage must not pass through either host-entry relaxation or generic handle
        // checks.
        if view.storage == MirTensorStorageLayout::Sparse {
            self.record_policy(SHAPE_KERNEL_SPARSE_STORAGE);
            return;
        }
        let host_owned_entry = self.allow_host_owned_tensor_entry
            && view.storage == MirTensorStorageLayout::HostOwned
            && view.locus == MirTensorLocusLayout::Host;
        if host_owned_entry {
            return;
        }
        if view.storage != MirTensorStorageLayout::DeviceHandle
            || view.locus != MirTensorLocusLayout::Device
        {
            self.record_policy(SHAPE_KERNEL_HOST_TENSOR_STORAGE);
        } else if !view.row_major || !view.contiguous || view.offset_elements != 0 {
            self.record_layout("kernel dense tensor view layout");
        } else if view.rank != 1 {
            self.record_layout(format!("kernel device view rank {}", view.rank));
        } else if let Some(element) = view.element.scalar() {
            if !matches!(
                element,
                MirScalarLayout::F16
                    | MirScalarLayout::Bf16
                    | MirScalarLayout::F32
                    | MirScalarLayout::F64
                    | MirScalarLayout::I8
                    | MirScalarLayout::I32
                    | MirScalarLayout::U32
                    | MirScalarLayout::I64
                    | MirScalarLayout::U64
                    | MirScalarLayout::D64
                    | MirScalarLayout::U8
            ) {
                self.record_layout(format!("kernel device view element {}", element.spelling()));
            }
        } else if let MirDeviceViewElement::Vector(vector) = view.element
            && (!is_device_view_vector(vector) || !is_device_vector_element(vector.element))
        {
            self.record_layout(format!(
                "kernel vector-element device view width {} element {}",
                vector.width,
                vector.element.spelling()
            ));
        } else if let MirDeviceViewElement::PackedInt { bits, signed } = view.element {
            // A bit-packed `tensor<uK|iK>` element has no kernel carrier yet
            // (#2561: the interpreter/CLIF/Metal/Rust waves own admission).
            let marker = format!("{}{bits}", if signed { 'i' } else { 'u' });
            self.record_layout(format!("kernel device view element {marker} is bit-packed"));
        } else if let MirDeviceViewElement::Record(record_ty) = view.element
            && let Err(refusal) =
                resolve_struct_layout(MirType::semantic(record_ty), self.validation)
        {
            // Preserve the struct resolver's reason instead of replacing it with an opaque element
            // error.
            self.record_layout(format!("kernel device view element: {}", refusal.reason()));
        }
    }

    /// Whether layout resolution identifies an `f16`, `i8`, or `u8` scalar; lookup failure is
    /// false.
    fn is_narrow_ty(&self, ty: MirType) -> bool {
        matches!(
            self.layouts.layout_for_type(ty).map(|layout| layout.kind),
            Ok(MirLayoutKind::Scalar(
                MirScalarLayout::F16 | MirScalarLayout::I8 | MirScalarLayout::U8
            ))
        )
    }

    /// Recognize narrow slots or narrow fields of resolved parameter layouts. Constants and
    /// value-ID operands return false: this is not a general provenance analysis. The result type
    /// check in `check_narrow_arithmetic` catches narrow-typed computations independently.
    fn is_narrow_operand(&self, operand: &MirOperand) -> bool {
        match operand {
            MirOperand::Temp(temp) => self.narrow_temps.contains(temp),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Local(local) => self.narrow_locals.contains(&local),
                MirPlaceBase::Temp(temp) => self.narrow_temps.contains(&temp),
            },
            MirOperand::Place(place) => {
                // Record-element views read `[index, field]`; the first named field
                // names the row's leaf.
                if let Some(layout) = self.record_view_base(place) {
                    let field = place
                        .projections
                        .iter()
                        .find_map(|projection| match projection {
                            MirProjection::Field(name) => Some(*name),
                            _ => None,
                        });
                    return field.is_some_and(|name| {
                        layout.fields.iter().any(|candidate| {
                            candidate.name == name && is_narrow_field_element(candidate)
                        })
                    });
                }
                // Genus and record parameters read named field chains; a chain's leaf
                // can sit inside a nested record layout.
                let param_layout = self
                    .genus_param_base(place)
                    .or_else(|| self.record_param_base(place));
                if let Some(layout) = param_layout {
                    return self
                        .parameter_chain_leaf(&layout.fields, &place.projections)
                        .is_some_and(|element| {
                            matches!(
                                element,
                                MirDeviceViewElement::Scalar(
                                    MirScalarLayout::F16
                                        | MirScalarLayout::I8
                                        | MirScalarLayout::U8
                                )
                            )
                        });
                }
                false
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => false,
        }
    }

    /// Refuse unary/binary computations with a recognized narrow operand or narrow result type.
    /// Plain copies are intentionally left alone so storage-width values can reach explicit
    /// conversions.
    fn check_narrow_arithmetic(&mut self, value: &MirValue) {
        let narrow = match &value.kind {
            MirValueKind::Unary { operand, .. } => self.is_narrow_operand(operand),
            MirValueKind::Binary { lhs, rhs, .. } => {
                self.is_narrow_operand(lhs) || self.is_narrow_operand(rhs)
            }
            _ => return,
        };
        if narrow || self.is_narrow_ty(value.ty) {
            self.record_policy(SHAPE_KERNEL_NARROW_ARITHMETIC);
        }
    }

    /// Identify arrays of `f32` for a specific refusal asking for an explicit vector fact. An
    /// array's element type alone cannot establish register-vector width or representation.
    fn is_vector_surrogate_element(&self, inner: TypeId) -> bool {
        matches!(
            self.types.get(inner),
            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
        )
    }

    /// Cache lane-form struct parameters' live packed uniform layouts. Empty outside
    /// lane form. Failed resolutions stay out of this cache and are reported separately by
    /// `check_genus_param`, so a missing cache row is not proof of layout validity.
    fn resolved_genus_params(
        &self,
        function: &MirFunction,
    ) -> FxHashMap<MirLocalId, MirStructLayout> {
        if !self.in_lane_form_function {
            return FxHashMap::default();
        }
        function
            .params
            .iter()
            .filter_map(|param| {
                let use_info = self.class_param_uses.get(&param.local)?;
                if use_info.uniform_fields.is_empty() {
                    return None;
                }
                crate::resolve_struct_uniform_layout(
                    param.ty,
                    self.validation,
                    &use_info.uniform_fields,
                )
                .ok()
                .map(|layout| (param.local, layout))
            })
            .collect()
    }

    /// Cache lane-form, non-`MutRef` structural-record parameters whose layouts resolve,
    /// alongside `genus_params`. Missing rows carry no admission; the parameter's own
    /// checks report the refusal reason.
    fn resolved_record_params(
        &self,
        function: &MirFunction,
    ) -> FxHashMap<MirLocalId, MirStructLayout> {
        if !self.in_lane_form_function {
            return FxHashMap::default();
        }
        function
            .params
            .iter()
            .filter(|param| param.mode != crate::MirParamMode::MutRef)
            .filter(|param| matches!(self.types.get(param.ty.semantic_id()), Type::Record(_)))
            .filter_map(|param| {
                resolve_struct_layout(param.ty, self.validation)
                    .ok()
                    .map(|layout| (param.local, layout))
            })
            .collect()
    }

    /// Cache lane-form, non-`MutRef` view parameters whose record elements resolve structurally.
    /// Missing view or record layouts leave no row; this helper itself records no gap.
    fn resolved_record_view_params(
        &self,
        function: &MirFunction,
    ) -> FxHashMap<MirLocalId, MirStructLayout> {
        if !self.in_lane_form_function {
            return FxHashMap::default();
        }
        function
            .params
            .iter()
            .filter(|param| param.mode != crate::MirParamMode::MutRef)
            .filter_map(|param| {
                let layout = self.layouts.layout_for_type(param.ty).ok()?;
                let MirLayoutKind::DeviceView(view) = layout.kind else {
                    return None;
                };
                let MirDeviceViewElement::Record(record_ty) = view.element else {
                    return None;
                };
                resolve_struct_layout(MirType::semantic(record_ty), self.validation)
                    .ok()
                    .map(|layout| (param.local, layout))
            })
            .collect()
    }

    /// Borrow a cached record-element parameter layout; temporary bases and absent rows yield
    /// `None`.
    fn record_view_base(&self, place: &MirPlace) -> Option<&MirStructLayout> {
        match place.base {
            MirPlaceBase::Local(local) => self.record_view_params.get(&local),
            MirPlaceBase::Temp(_) => None,
        }
    }

    /// Admit structural records (`Type::Record`, read-only packed) and flattened nominal class
    /// parameters (`Type::Struct`, both read-only and `mut`, with dead-field stripping).
    fn check_genus_param(&mut self, param: &MirParam) {
        let Some(def_id) = crate::class_param::struct_def_of_type(param.ty, self.validation) else {
            if param.mode == crate::MirParamMode::MutRef {
                self.record_policy(SHAPE_GENUS_PARAM_MUTABLE);
            } else if let Err(refusal) = resolve_struct_layout(param.ty, self.validation) {
                self.record_layout(format!("{SHAPE_GENUS_PARAM}: {}", refusal.reason()));
            }
            return;
        };
        if self.validation.opaque_structs.contains(&def_id) {
            self.record_layout(format!(
                "{SHAPE_GENUS_PARAM}: {}",
                crate::StructLayoutRefusal::OpaqueGenus.reason()
            ));
            return;
        }
        // Declared generic parameters are expected on a specialized application: its own
        // arguments bind them, and the field types below instantiate per application. Only
        // an unapplied generic genus stays refused.
        let instantiated_fields =
            match crate::class_param::applied_class_of_type(param.ty, self.validation) {
                Some(applied) if applied.args.is_some() => {
                    match crate::class_param::applied_class_field_types(applied, self.validation) {
                        Some(pairs) => Some(pairs),
                        None => {
                            self.record_layout(format!(
                                "{SHAPE_GENUS_PARAM}: {}",
                                crate::StructLayoutRefusal::UnknownFields.reason()
                            ));
                            return;
                        }
                    }
                }
                _ => None,
            };
        if instantiated_fields.is_none()
            && self
                .validation
                .struct_type_params
                .get(&def_id)
                .is_some_and(|params| !params.is_empty())
        {
            self.record_layout(format!(
                "{SHAPE_GENUS_PARAM}: {}",
                crate::StructLayoutRefusal::Generic.reason()
            ));
            return;
        }
        let (Some(order), Some(fields)) = (
            self.validation.struct_field_order.get(&def_id).cloned(),
            self.validation.struct_fields.get(&def_id).cloned(),
        ) else {
            self.record_layout(format!(
                "{SHAPE_GENUS_PARAM}: {}",
                crate::StructLayoutRefusal::UnknownFields.reason()
            ));
            return;
        };
        if instantiated_fields.is_none() && order.is_empty() {
            self.record_layout(format!(
                "{SHAPE_GENUS_PARAM}: {}",
                crate::StructLayoutRefusal::EmptyGenus.reason()
            ));
            return;
        }
        let Some(use_info) = self.class_param_uses.get(&param.local).cloned() else {
            return;
        };
        let rows: Vec<(radix_lexer::Symbol, MirType)> = match instantiated_fields {
            Some(pairs) => pairs,
            None => order
                .iter()
                .filter_map(|name| fields.get(name).map(|ty| (*name, *ty)))
                .collect(),
        };
        for (name, field_ty) in rows {
            if !use_info.whole_used && !use_info.used_fields.contains(&name) {
                continue;
            }
            if crate::is_tensor_field_type(field_ty, self.validation) {
                self.check_device_type(field_ty);
            } else if let Err(refusal) =
                crate::resolve_struct_uniform_layout(param.ty, self.validation, &[name])
            {
                // A nested class field resolves recursively here: scalar-only
                // nesting is admitted, and a tensor anywhere inside it keeps the
                // resolver's named refusal.
                self.record_layout(format!("{SHAPE_GENUS_PARAM}: {}", refusal.reason()));
            }
        }
        if !use_info.uniform_fields.is_empty()
            && let Err(refusal) = crate::resolve_struct_uniform_layout(
                param.ty,
                self.validation,
                &use_info.uniform_fields,
            )
        {
            self.record_layout(format!("{SHAPE_GENUS_PARAM}: {}", refusal.reason()));
        }
    }

    /// Check fields of a scalarized local struct without requiring a packed parameter layout.
    /// Generic, opaque, empty, unknown-field, and nested-struct forms are refused. Other fields
    /// recurse through ordinary value-type checks, so a vector field can use register-vector
    /// admission even when its packed parameter representation would be unsuitable.
    fn check_genus_local_type(&mut self, ty: MirType) {
        let Type::Struct(def_id) = self.types.get(ty.semantic_id()).clone() else {
            return;
        };
        let validation = self.validation;
        if validation
            .struct_type_params
            .get(&def_id)
            .is_some_and(|params| !params.is_empty())
        {
            self.record_policy(SHAPE_GENUS_LOCAL_GENERIC);
        }
        if validation.opaque_structs.contains(&def_id) {
            self.record_policy(SHAPE_GENUS_LOCAL_OPAQUE);
        }
        let Some(order) = validation.struct_field_order.get(&def_id) else {
            self.record_policy(SHAPE_GENUS_LOCAL_UNKNOWN_FIELDS);
            return;
        };
        if order.is_empty() {
            self.record_policy(SHAPE_GENUS_LOCAL_EMPTY);
            return;
        }
        let Some(fields) = validation.struct_fields.get(&def_id) else {
            self.record_policy(SHAPE_GENUS_LOCAL_UNKNOWN_FIELDS);
            return;
        };
        for name in order {
            let Some(field_ty) = fields.get(name).copied() else {
                self.record_policy(SHAPE_GENUS_LOCAL_UNKNOWN_FIELDS);
                continue;
            };
            if matches!(self.types.get(field_ty.semantic_id()), Type::Struct(_)) {
                self.record_policy(SHAPE_GENUS_LOCAL_NESTED);
            } else {
                self.check_device_type(field_ty);
            }
        }
    }

    /// Refuse every statement destination rooted at a cached structural-record parameter,
    /// scalar/vector uniform field, or non-writable class tensor field. Element writes through a
    /// `mut` tensor field under a `MutRef` class parameter are admitted.
    fn check_genus_write(&mut self, stmt: &MirStatement) {
        let destination = match &stmt.kind {
            MirStatementKind::Assign { place, .. } => Some(place),
            MirStatementKind::Call { destination, .. }
            | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
            MirStatementKind::Construct { destination, .. } => Some(destination),
        };
        let Some(place) = destination else {
            return;
        };
        if self.record_param_base(place).is_some() {
            self.record_policy(SHAPE_GENUS_PARAM_WRITE);
            return;
        }
        let MirPlaceBase::Local(local) = place.base else {
            return;
        };
        let Some(use_info) = self.class_param_uses.get(&local) else {
            return;
        };
        let Some(MirProjection::Field(field)) = place.projections.first() else {
            self.record_policy(SHAPE_GENUS_PARAM_WRITE);
            return;
        };
        if let Some(tensor_field) = use_info.tensor_field(*field) {
            let indexed_element = matches!(
                place.projections.get(1),
                Some(MirProjection::Index(_) | MirProjection::ProvenIndex(_))
            );
            if !indexed_element || !tensor_field.declared_mutable {
                self.record_policy(SHAPE_GENUS_PARAM_WRITE);
            } else if use_info.param_mode != crate::MirParamMode::MutRef {
                self.record_policy(SHAPE_GENUS_PARAM_MUTABLE);
            }
        } else {
            self.record_policy(SHAPE_GENUS_PARAM_WRITE);
        }
    }

    /// Borrow a cached struct-parameter layout by local base; `None` grants no special handling.
    fn genus_param_base(&self, place: &MirPlace) -> Option<&MirStructLayout> {
        match place.base {
            MirPlaceBase::Local(local) => self.genus_params.get(&local),
            MirPlaceBase::Temp(_) => None,
        }
    }

    /// Borrow a cached record-parameter layout by local base; `None` grants no special handling.
    fn record_param_base(&self, place: &MirPlace) -> Option<&MirStructLayout> {
        match place.base {
            MirPlaceBase::Local(local) => self.record_params.get(&local),
            MirPlaceBase::Temp(_) => None,
        }
    }

    /// Walk a named field chain through nested `Record`-element layouts, returning the
    /// final field's element when every step names a declared field. A chain that steps
    /// past a leaf, names an unknown field, takes a non-field projection, or is empty
    /// yields `None`. Ending on a nested record yields that record element.
    fn parameter_chain_leaf(
        &self,
        root_fields: &[MirStructField],
        projections: &[MirProjection],
    ) -> Option<MirDeviceViewElement> {
        if projections.is_empty() {
            return None;
        }
        let mut nested: Option<MirStructLayout> = None;
        for (depth, projection) in projections.iter().enumerate() {
            let MirProjection::Field(name) = projection else {
                return None;
            };
            let fields = nested.as_ref().map_or(root_fields, |layout| &layout.fields);
            let field = fields.iter().find(|field| field.name == *name)?;
            match field.element {
                MirDeviceViewElement::Record(record_ty) if depth + 1 == projections.len() => {
                    return Some(MirDeviceViewElement::Record(record_ty));
                }
                MirDeviceViewElement::Record(record_ty) => {
                    nested = Some(
                        resolve_struct_layout(MirType::semantic(record_ty), self.validation)
                            .ok()?,
                    );
                }
                MirDeviceViewElement::Vector(vector) => {
                    if depth + 1 == projections.len() {
                        return Some(MirDeviceViewElement::Vector(vector));
                    }
                    if depth + 2 == projections.len()
                        && matches!(
                            projections[depth + 1],
                            MirProjection::VectorLane(_)
                                | MirProjection::Index(_)
                                | MirProjection::ProvenIndex(_)
                        )
                    {
                        return Some(MirDeviceViewElement::Scalar(vector.element));
                    }
                    return None;
                }
                element if depth + 1 == projections.len() => return Some(element),
                _ => return None,
            }
        }
        None
    }

    /// Whether a parameter place reads an admitted named field chain: the chain walk
    /// must end on a real field, and parameters take no index or lane projections and
    /// no whole-parameter reads.
    fn parameter_field_chain_admitted(
        &self,
        root_fields: &[MirStructField],
        projections: &[MirProjection],
    ) -> bool {
        self.parameter_chain_leaf(root_fields, projections)
            .is_some()
    }

    /// Apply parameter-specific projection rules before the generic device projection set. Cached
    /// structs and records permit named field-chain reads that walk nested record layouts;
    /// record views permit an index plus field and optional index/lane suffix. Lane field places
    /// also have a scalarization allowance. Otherwise only index, proven index, vector lane, and
    /// matrix cell projections pass. Prior validation owns projection typing.
    fn check_place(&mut self, place: &MirPlace) {
        if let MirPlaceBase::Local(local) = place.base
            && let Some(use_info) = self.class_param_uses.get(&local)
        {
            match place.projections.first() {
                Some(MirProjection::Field(field)) => {
                    if use_info.tensor_field(*field).is_some() {
                        let valid_tensor_rest = match &place.projections[1..] {
                            [] => true,
                            [
                                MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                                rest @ ..,
                            ] => rest.iter().all(|projection| {
                                matches!(
                                    projection,
                                    MirProjection::Index(_)
                                        | MirProjection::ProvenIndex(_)
                                        | MirProjection::VectorLane(_)
                                        | MirProjection::Field(_)
                                )
                            }),
                            _ => false,
                        };
                        if !valid_tensor_rest {
                            self.record_policy(SHAPE_DEVICE_PLACE_PROJECTION);
                        }
                    } else if let Some(layout) = self.genus_params.get(&local)
                        && !self.parameter_field_chain_admitted(&layout.fields, &place.projections)
                    {
                        self.record_policy(SHAPE_GENUS_PARAM_PROJECTION);
                    }
                }
                _ => {
                    self.record_policy(SHAPE_GENUS_PARAM_PROJECTION);
                }
            }
            return;
        }
        if let Some(layout) = self.genus_param_base(place) {
            if !self.parameter_field_chain_admitted(&layout.fields, &place.projections) {
                self.record_policy(SHAPE_GENUS_PARAM_PROJECTION);
            }
            return;
        }
        // Structural-record parameters follow the same read-only named-field rules, with
        // chains walking nested record layouts.
        if let Some(layout) = self.record_param_base(place) {
            if !self.parameter_field_chain_admitted(&layout.fields, &place.projections) {
                self.record_policy(SHAPE_GENUS_PARAM_PROJECTION);
            }
            return;
        }
        // Record elements are accessed through a view index; whole-record loads are not this path.
        if let Some(layout) = self.record_view_base(place) {
            let field_read =
                |name: &radix_lexer::Symbol| layout.fields.iter().any(|field| field.name == *name);
            let admitted = match place.projections.as_slice() {
                [
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    MirProjection::Field(name),
                ]
                | [
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    MirProjection::Field(name),
                    MirProjection::Index(_)
                    | MirProjection::ProvenIndex(_)
                    | MirProjection::VectorLane(_),
                ] => field_read(name),
                _ => false,
            };
            if !admitted {
                self.record_policy(SHAPE_DEVICE_PLACE_PROJECTION);
            }
            return;
        }
        // Scalarized local fields use a direct field place or one vector-lane suffix. This is a
        // shape allowance; the validator, not this branch, establishes the base and field types.
        if self.in_lane_form_function
            && matches!(
                place.projections.as_slice(),
                [MirProjection::Field(_)] | [MirProjection::Field(_), MirProjection::VectorLane(_)]
            )
        {
            return;
        }
        if !place.projections.iter().all(|projection| {
            matches!(
                projection,
                MirProjection::Index(_)
                    | MirProjection::ProvenIndex(_)
                    | MirProjection::VectorLane(_)
                    | MirProjection::MatrixCell { .. }
            )
        }) {
            self.record_policy(SHAPE_DEVICE_PLACE_PROJECTION);
        }
    }

    /// Whether a base is an output-set carrier recognized for this function, not its whole source.
    fn is_result_aggregation_slot(&self, base: &MirPlaceBase) -> bool {
        self.result_aggregation_slots.contains(base)
    }

    /// Whether a base holds a recognized constant throw payload; no throw analysis means false.
    fn is_throw_slot(&self, base: &MirPlaceBase) -> bool {
        self.throw_slots
            .as_ref()
            .is_some_and(|slots| slots.contains(base))
    }

    /// Whether an unread candidate can bypass assignment value classification. Requires an
    /// unprojected destination, no result-aggregation slot, a pure constant operand, and a value
    /// layout outside the baseline scalar set. A dead slot alone does not authorize expressions,
    /// place copies, runtime calls, or projected writes; those retain normal checks.
    fn is_dead_non_kernel_scalar_const_copy(&self, place: &MirPlace, value: &MirValue) -> bool {
        place.projections.is_empty()
            && !self.is_result_aggregation_slot(&place.base)
            && self.dead_const_copy_slots.contains(&place.base)
            && matches!(&value.kind, MirValueKind::Operand(MirOperand::Constant(_)))
            && is_non_kernel_scalar_layout(self.layouts, value.ty)
    }
}

impl MirVisitor for DeviceSafeClassifier<'_> {
    /// Select bodies by role and rebuild every function-local allowance before visiting
    /// declarations. No save/restore is needed: `walk_function` never descends into another
    /// function, and subsequent selected bodies overwrite the caches. Unselected bodies are skipped
    /// completely.
    fn visit_function(&mut self, function: &MirFunction) {
        self.in_device_function = self.device.role_for_function(function).is_some();

        if self.in_device_function {
            classify_structured_allowances(self, function);
            classify_device_function_slots(self, function);
            crate::visit::walk_function(self, function);
        }
    }

    /// Apply struct/record-parameter memory rules only in lane form; other parameters use
    /// value-type rules.
    fn visit_param(&mut self, param: &MirParam) {
        if self.in_device_function {
            if self.in_lane_form_function
                && (crate::class_param::struct_def_of_type(param.ty, self.validation).is_some()
                    || matches!(self.types.get(param.ty.semantic_id()), Type::Record(_)))
            {
                self.check_genus_param(param);
            } else {
                self.check_device_type(param.ty);
            }
        }
    }

    /// Check runtime locals, excluding cached struct parameters and recognized non-runtime
    /// carriers. Producer statements are still checked separately; skipping a declaration is not
    /// dead-code removal.
    fn visit_local(&mut self, local: &MirLocal) {
        if self.in_device_function
            && !self.genus_params.contains_key(&local.id)
            && !self.class_param_uses.contains_key(&local.id)
            && !self.record_params.contains_key(&local.id)
            && !self
                .result_aggregation_slots
                .contains(&MirPlaceBase::Local(local.id))
            && !self.dead_fold_artifact_slots.locals.contains(&local.id)
            && !self.dead_const_copy_slots.locals.contains(&local.id)
            && !self.is_throw_slot(&MirPlaceBase::Local(local.id))
            && !self.literal_indexed_access.as_ref().is_some_and(|plan| {
                plan.is_index_slot(&MirPlace::local(local.id))
                    || plan.is_get_slot(MirSlot::Local(local.id))
            })
        {
            self.check_device_type(local.ty);
        }
    }

    /// Apply the same declaration exceptions to function-local temporary IDs.
    fn visit_temp(&mut self, temp: &MirTemp) {
        if self.in_device_function
            && !self
                .result_aggregation_slots
                .contains(&MirPlaceBase::Temp(temp.id))
            && !self.dead_fold_artifact_slots.temps.contains(&temp.id)
            && !self.dead_const_copy_slots.temps.contains(&temp.id)
            && !self.is_throw_slot(&MirPlaceBase::Temp(temp.id))
            && !self.literal_indexed_access.as_ref().is_some_and(|plan| {
                plan.is_index_slot(&MirPlace::temp(temp.id))
                    || plan.is_get_slot(MirSlot::Temp(temp.id))
            })
        {
            self.check_device_type(temp.ty);
        }
    }

    /// Check writes first, then dispatch supported runtime families or restrict artifact traversal.
    /// Ordinary calls and unsupported runtime calls record a gap without walking children; admitted
    /// runtime calls normally walk destinations and operands. This is not an exhaustive error
    /// listing.
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        if !self.in_device_function {
            return;
        }
        self.check_genus_write(stmt);
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                classify_assign_statement(self, stmt, place, value);
            }
            MirStatementKind::Call { .. } => self.record_policy(SHAPE_DEVICE_FUNCTION_CALL),
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::GpuBuiltin(_)) =>
            {
                crate::visit::walk_stmt(self, stmt);
            }
            MirStatementKind::RuntimeCall {
                destination,
                call:
                    MirRuntimeCall {
                        intrinsic:
                            MirIntrinsic::Collection(
                                MirCollectionOp::TensorGet | MirCollectionOp::TensorSet,
                            ),
                        args,
                        ..
                    },
            } if self.literal_indexed_access.is_some() => {
                classify_literal_indexed_access(self, destination.as_ref(), args);
            }
            MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                        ..
                    },
                ..
            } => crate::visit::walk_stmt(self, stmt),
            MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::Atomic(op),
                        ..
                    },
                ..
            } => self.record_policy(format!("kernel atomic runtime call {}", op.spelling())),
            MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
                        ..
                    },
                ..
            } => self.record_policy(SHAPE_KERNEL_TENSOR_VIEW_OP),
            // These tensor operations and reduction/scan forms have shared recipe-planning paths.
            // Admission here checks their children, not whether every target implements the recipe.
            // The target's planner/emitter must still refuse unsupported operations or shapes.
            MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic:
                            MirIntrinsic::Collection(
                                MirCollectionOp::Sum
                                    | MirCollectionOp::TensorMean
                                    | MirCollectionOp::TensorMax
                                    | MirCollectionOp::TensorMin
                                    | MirCollectionOp::TensorMatMul
                                    | MirCollectionOp::TensorQuantizedMatMul
                                    | MirCollectionOp::TensorSsmConv1d
                                    | MirCollectionOp::TensorSsmScan
                                    | MirCollectionOp::TensorGroupedMatMul
                                    | MirCollectionOp::TensorBatchedAttention
                                    | MirCollectionOp::TensorTranspose
                                    | MirCollectionOp::TensorSumAxis
                                    | MirCollectionOp::TensorSoftmax
                                    | MirCollectionOp::TensorLayerNorm
                                    | MirCollectionOp::TensorRmsNorm
                                    | MirCollectionOp::TensorRope
                                    | MirCollectionOp::TensorRopeHalf
                                    | MirCollectionOp::TensorGather
                                    | MirCollectionOp::TensorCausalMaskedSoftmax
                                    | MirCollectionOp::TensorAdd
                                    | MirCollectionOp::TensorSub
                                    | MirCollectionOp::TensorMul
                                    | MirCollectionOp::TensorDiv
                                    | MirCollectionOp::TensorNeg
                                    | MirCollectionOp::TensorFill
                                    | MirCollectionOp::TensorExpand
                                    | MirCollectionOp::TensorRelu
                                    | MirCollectionOp::TensorGelu
                                    | MirCollectionOp::TensorMath(
                                        MirMathFunction::Sqrt | MirMathFunction::Exp
                                            | MirMathFunction::Sin | MirMathFunction::Cos,
                                    )
                                    | MirCollectionOp::TensorLdexp,
                            )
                            | MirIntrinsic::FilumReduce(_)
                            | MirIntrinsic::Scan(_)
                            // Pointwise lifts share the tensor-expression path. Operators outside
                            // this closed set keep the runtime-call refusal instead of being
                            // approximated.
                            | MirIntrinsic::TensorLift(
                                MirLiftOp::Add
                                | MirLiftOp::Sub
                                | MirLiftOp::Mul
                                | MirLiftOp::Neg
                                | MirLiftOp::Div
                                | MirLiftOp::TrueDiv
                                | MirLiftOp::Lt
                                | MirLiftOp::Gt
                                | MirLiftOp::LtEq
                                | MirLiftOp::GtEq
                                | MirLiftOp::Eq
                                | MirLiftOp::NotEq
                                | MirLiftOp::And
                                | MirLiftOp::Or
                                | MirLiftOp::Not
                                | MirLiftOp::Select,
                            ),
                        ..
                    },
                ..
            } => {
                crate::visit::walk_stmt(self, stmt);
            }
            // Scalar casts, d64 store conversions, and d64-to-integer conversions with their
            // authored rounding hint require structured lane control flow; the target still
            // checks the conversion pair and fault behavior.
            MirStatementKind::RuntimeCall { call, .. }
                if (self.in_lane_form_function || self.in_single_lane_function)
                    && (self.is_plain_scalar_conversion(call)
                        || self.is_d64_store_conversion(call)
                        || self.is_d64_int_conversion(call)) =>
            {
                crate::visit::walk_stmt(self, stmt);
            }
            MirStatementKind::RuntimeCall { call, .. }
                if (self.in_lane_form_function || self.in_single_lane_function)
                    && (self.is_scalar_extremum(call)
                        || matches!(
                            call.intrinsic,
                            MirIntrinsic::Collection(MirCollectionOp::Ldexp)
                        )) =>
            {
                crate::visit::walk_stmt(self, stmt);
            }
            // Keep rejected collection names visible so the caller can identify the unsupported op.
            MirStatementKind::RuntimeCall { call, .. } => {
                reject_runtime_call(self, call);
            }
            MirStatementKind::Construct {
                aggregate,
                destination,
            } => {
                classify_construct_statement(self, stmt, aggregate, destination);
            }
        }
    }

    /// Admit edge kinds only when a structurizer supplies a lowering for the body's reachable
    /// edges. Constant-text errors are fault sites rather than host text values. Unsupported
    /// edges record a policy gap and still walk operands, while unsupported call/error
    /// conventions record ABI gaps.
    fn visit_terminator(&mut self, terminator: &MirTerminator) {
        if !self.in_device_function {
            return;
        }
        match &terminator.kind {
            MirTerminatorKind::Return(_) | MirTerminatorKind::ReturnThread => {
                crate::visit::walk_terminator(self, terminator);
            }
            // The region tree represents reachable lane edges; the structurizer supports a
            // reachable Unreachable terminator like any other edge.
            MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Branch { .. }
            | MirTerminatorKind::Unreachable
                if self.in_lane_form_function || self.in_single_lane_function =>
            {
                crate::visit::walk_terminator(self, terminator);
            }
            // A body whose CFG structurizes has a lowering for every reachable edge. Recognizer
            // content checks are gone: return blocks with temps-only statements are covered by
            // the ordinary statement walk, and the single indexed output write is a target ABI
            // concern left to the target's own admission.
            MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Branch { .. }
            | MirTerminatorKind::Unreachable
                if self.structurized_cfg =>
            {
                crate::visit::walk_terminator(self, terminator);
            }
            MirTerminatorKind::TryCall { .. } => self.record_abi(SHAPE_TRY_CALL),
            MirTerminatorKind::ReturnError(_) if self.throw_slots.is_some() => {}
            MirTerminatorKind::ReturnError(_) => {
                self.record_abi(SHAPE_RETURN_ERROR_DEVICE_TERMINATOR);
            }
            MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Branch { .. }
            | MirTerminatorKind::Switch { .. }
            | MirTerminatorKind::Unreachable => {
                self.record_policy(format!("device {} terminator", terminator.kind.kind_name()));
                crate::visit::walk_terminator(self, terminator);
            }
        }
    }

    /// Check computed value types except recognized output tuples, literal-get aliases, and tensor
    /// unaries with a recipe path. Still check narrow arithmetic and walk all child operands.
    fn visit_value(&mut self, value: &MirValue) {
        if self.in_device_function {
            // Only operand copies from known output-set carriers bypass the tuple value check;
            // returning tuples elsewhere must not grant every computation the same exception.
            let is_result_aggregation = match &value.kind {
                MirValueKind::Operand(MirOperand::Place(place)) => {
                    self.is_result_aggregation_slot(&place.base)
                }
                MirValueKind::Operand(MirOperand::Temp(temp)) => {
                    self.result_aggregation_slots.temps.contains(temp)
                }
                _ => false,
            };
            let is_literal_get_alias = match &value.kind {
                MirValueKind::Operand(operand) => {
                    MirSlot::from_operand(operand).is_some_and(|slot| {
                        self.literal_indexed_access
                            .as_ref()
                            .is_some_and(|plan| plan.is_get_slot(slot))
                    })
                }
                _ => false,
            };
            // The shared unary set is constrained to tensor results. Scalar unaries still need
            // their ordinary type admission; this exception is not a general math-function
            // capability flag.
            let admitted_tensor_unary = is_admitted_tensor_unary_value(self.types, value);
            if !is_result_aggregation && !is_literal_get_alias && !admitted_tensor_unary {
                self.check_device_type(value.ty);
            }
            self.check_narrow_arithmetic(value);
            crate::visit::walk_value(self, value);
        }
    }

    /// Check projection shape and then visit index operands; no storage or type facts are mutated.
    fn visit_place(&mut self, place: &MirPlace) {
        if self.in_device_function {
            self.check_place(place);
            crate::visit::walk_place(self, place);
        }
    }

    /// Bypass the container type of tuple constructs, which can represent flattened output sets.
    /// Slot and assigned-value checks separately restrict tuple carriers to recognized output sets.
    /// Other aggregates keep their own type check as well as the field operand walk.
    fn visit_aggregate(&mut self, aggregate: &MirAggregate) {
        if self.in_device_function {
            if !matches!(aggregate.kind, MirAggregateKind::Tuple) {
                self.check_device_type(aggregate.ty);
            }
            crate::visit::walk_aggregate(self, aggregate);
        }
    }
}

/// Bypass artifact value traversal only through the relevant per-function exception. Destination
/// places are always checked, even when an artifact or constant payload is not a runtime device
/// value. Other assignments receive the complete standard statement walk.
fn classify_assign_statement(
    classifier: &mut DeviceSafeClassifier<'_>,
    stmt: &MirStatement,
    place: &MirPlace,
    value: &MirValue,
) {
    // Fold artifacts include the temp-to-local copies left after shape folding. Avoid classifying
    // an unread artifact as a runtime aggregate, while retaining the destination projection check.
    // The MIR producer remains in place: only its classification traversal changes. Target planning
    // still has to recognize the artifact in the unchanged body.
    if is_fold_artifact_type(classifier.types, value.ty)
        && classifier.dead_fold_artifact_slots.contains(&place.base)
    {
        classifier.visit_place(place);
    } else if place.projections.is_empty() && classifier.is_throw_slot(&place.base) {
        // Constant text is named by the fault site instead of materialized as a host value.
        classifier.visit_place(place);
    } else if classifier.is_dead_non_kernel_scalar_const_copy(place, value) {
        // The stricter predicate excludes projected writes and nonconstant computation. Skipping
        // only this value check cannot authorize an arbitrary dead scalar producer.
        classifier.visit_place(place);
    } else {
        crate::visit::walk_stmt(classifier, stmt);
    }
}

/// Classify construction while separating literal indices, dead arrays/tensors, and runtime values.
/// A proven index carrier needs only a destination walk. Dead fold constructs skip aggregate and
/// field traversal; lane structs, vectors, matrices, and tuples use the normal aggregate walk.
/// Other live constructs record a policy gap before their children are examined.
fn classify_construct_statement(
    classifier: &mut DeviceSafeClassifier<'_>,
    stmt: &MirStatement,
    aggregate: &MirAggregate,
    destination: &MirPlace,
) {
    // Compile-time coordinate carriers are already proven by the literal-access plan and need not
    // be representable as device arrays. Do not apply that exception without a complete plan.
    let literal_index = classifier
        .literal_indexed_access
        .as_ref()
        .is_some_and(|plan| plan.is_index_slot(destination));
    if literal_index {
        classifier.visit_place(destination);
        return;
    }
    let dead_fold_artifact = classifier
        .dead_fold_artifact_slots
        .contains(&destination.base)
        && matches!(
            aggregate.kind,
            MirAggregateKind::Array | MirAggregateKind::Tensor
        );
    // Lane-local structs are field-wise values; visit_aggregate still checks their declared fields.
    let lane_form_struct =
        matches!(aggregate.kind, MirAggregateKind::Struct(_)) && classifier.in_lane_form_function;
    if !dead_fold_artifact
        && !lane_form_struct
        && !matches!(
            aggregate.kind,
            MirAggregateKind::Vector | MirAggregateKind::Matrix | MirAggregateKind::Tuple
        )
    {
        classifier.record_policy(SHAPE_KERNEL_AGGREGATE_CONSTRUCT);
    }
    // The entire unread array/tensor construct is an artifact, but its destination remains subject
    // to place checks. Live aggregates never take this branch.
    if dead_fold_artifact {
        classifier.visit_place(destination);
    } else {
        crate::visit::walk_stmt(classifier, stmt);
    }
}

/// Walk the runtime receiver, optional destination, and set value, omitting the proven index
/// carrier. Only called for TensorGet/TensorSet when the shared plan exists; prior validation
/// establishes operand arity, and the plan accounts for compile-time coordinates and get-result
/// carriers.
fn classify_literal_indexed_access(
    classifier: &mut DeviceSafeClassifier<'_>,
    destination: Option<&MirPlace>,
    args: &[MirOperand],
) {
    if let Some(destination) = destination {
        classifier.visit_place(destination);
    }
    if let Some(receiver) = args.first() {
        classifier.visit_operand(receiver);
    }
    if args.len() == 3 {
        classifier.visit_operand(&args[2]);
    }
}

/// Record one generic or operation-named policy gap without descending into the rejected call.
fn reject_runtime_call(classifier: &mut DeviceSafeClassifier<'_>, call: &MirRuntimeCall) {
    let op_name = runtime_call_op_name(&call.intrinsic);
    let shape = if op_name.is_empty() {
        SHAPE_KERNEL_RUNTIME_CALL.to_owned()
    } else {
        format!("{SHAPE_KERNEL_RUNTIME_CALL} {op_name}")
    };
    classifier.record_policy(shape);
}

/// Rebuild CFG and parameter-layout allowances for a selected function before walking it. Helper
/// discovery alone is insufficient: reduction/scan helpers must also structurize. Parameter maps
/// depend on that decision, and narrow-slot sets must be ready before arithmetic is visited.
/// Async/generator posture and unrecognized multi-block shapes record policy gaps independently.
fn classify_structured_allowances(
    classifier: &mut DeviceSafeClassifier<'_>,
    function: &MirFunction,
) {
    classifier.structurized_cfg =
        crate::structurize::structurize_duplicating_tails(function).is_ok();
    classifier.in_single_lane_function =
        is_structurizable_single_lane(function, classifier.validation);
    classifier.in_lane_form_function = is_structurizable_lane_form(function)
        || (classifier.reduction_terms.contains(&function.id) && classifier.structurized_cfg);
    classifier.class_param_uses = if classifier.in_lane_form_function {
        crate::class_param::collect_class_param_uses(function, classifier.validation)
    } else {
        FxHashMap::default()
    };
    classifier.genus_params = classifier.resolved_genus_params(function);
    classifier.record_params = classifier.resolved_record_params(function);
    classifier.record_view_params = classifier.resolved_record_view_params(function);
    classifier.narrow_locals = function
        .locals
        .iter()
        .filter(|local| classifier.is_narrow_ty(local.ty))
        .map(|local| local.id)
        .collect();
    classifier.narrow_temps = function
        .temps
        .iter()
        .filter(|temp| classifier.is_narrow_ty(temp.ty))
        .map(|temp| temp.id)
        .collect();
    if function.is_async || function.is_generator {
        classifier.record_policy(SHAPE_ASYNC_GENERATOR_DEVICE_FN);
    }
    if function.blocks.len() != 1
        && !classifier.structurized_cfg
        && !classifier.in_lane_form_function
        && !classifier.in_single_lane_function
    {
        classifier.record_policy(SHAPE_DEVICE_MULTI_BLOCK_CFG);
    }
}

/// Classify return/error channels and compute per-function non-runtime carrier exceptions. Every
/// throw must be recognized before text slots can be exempted. Tuple returns check each output type
/// separately because the ABI flattens the result container; struct returns are not scalarized. Run
/// this before declaration/body traversal so producer and slot exceptions use the same facts.
fn classify_device_function_slots(
    classifier: &mut DeviceSafeClassifier<'_>,
    function: &MirFunction,
) {
    // ReturnError operands are skipped only after all throws fit the constant-text fault ABI.
    // Some(empty) is meaningful for a text-error function with no throws; it is not a failed scan.
    classifier.throw_slots = crate::abi::throw_sites(function, classifier.types).map(|sites| {
        sites
            .into_iter()
            .filter_map(|site| site.slot)
            .collect::<Vec<_>>()
    });
    if function.error_ty.is_some() && classifier.throw_slots.is_none() {
        classifier.record_abi(SHAPE_FAILABLE_DEVICE_FN);
    }
    match classifier.types.get(function.return_ty.semantic_id()) {
        Type::Tuple(elements) if !elements.is_empty() => {
            for element in elements {
                classifier.check_device_type(MirType::semantic(*element));
            }
        }
        Type::Struct(_) | Type::Record(_) => classifier.record_policy(format!(
            "device aggregate value type {:?}",
            classifier.types.get(function.return_ty.semantic_id())
        )),
        _ => classifier.check_device_type(function.return_ty),
    }
    if let Some(error_ty) = function.error_ty
        && classifier.throw_slots.is_none()
    {
        classifier.check_device_type(error_ty);
    }
    // Declaration exceptions must be available before walk_function reaches locals and temps. The
    // statement classifiers then constrain which producers may bypass value traversal.
    classifier.dead_fold_artifact_slots = dead_fold_artifact_slots(function, classifier.types);
    classifier.dead_const_copy_slots =
        dead_non_kernel_scalar_const_slots(function, classifier.layouts);
    classifier.literal_indexed_access =
        LiteralIndexedAccessPlan::for_function(function, classifier.types);
    classifier.result_aggregation_slots =
        crate::device::result_aggregation::multi_output_result_aggregation_slots(
            function,
            classifier.types,
        );
}

/// Packed device-view vectors admit widths two, three and four; the layout resolver
/// separately restricts width three to four-byte lanes.
fn is_device_view_vector(vector: crate::MirDeviceVectorLayout) -> bool {
    matches!(vector.width, 2..=4) && (vector.width != 3 || vector.element.size_bits() == 32)
}

/// Whether a struct-field element is a narrow scalar carrier (`f16`, `i8`, `u8`).
fn is_narrow_field_element(field: &MirStructField) -> bool {
    matches!(
        field.element,
        MirDeviceViewElement::Scalar(
            MirScalarLayout::F16 | MirScalarLayout::I8 | MirScalarLayout::U8
        )
    )
}

/// Scalar element set for explicit register vectors, distinct from standalone scalar admission.
/// Narrow integer lanes may be represented here without granting standalone narrow arithmetic.
fn is_device_vector_element(element: MirScalarLayout) -> bool {
    matches!(
        element,
        MirScalarLayout::Bool
            | MirScalarLayout::I8
            | MirScalarLayout::I16
            | MirScalarLayout::I32
            | MirScalarLayout::U8
            | MirScalarLayout::U16
            | MirScalarLayout::U32
            | MirScalarLayout::F32
    )
}

/// Whether a unary has a tensor result and an operation admitted by `device_program_plans`. This
/// ties the type-check exception to the shared tensor-expression set, not scalar unary support.
fn is_admitted_tensor_unary_value(types: &TypeTable, value: &MirValue) -> bool {
    let MirValueKind::Unary { op, .. } = &value.kind else {
        return false;
    };
    crate::collection_recipe_ops::is_admitted_tensor_unary(*op)
        && matches!(types.get(value.ty.semantic_id()), Type::Tensor(_, _))
}

/// Only `f32` register-matrix elements pass the shared gate, regardless of broader target types.
fn is_device_matrix_element(element: MirScalarLayout) -> bool {
    matches!(element, MirScalarLayout::F32)
}

#[cfg(test)]
#[path = "safe_runtime_call_name_test.rs"]
mod safe_runtime_call_name_test;
