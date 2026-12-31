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
//! narrowly identified lowering artifacts. Per-function analyses run atomically before
//! declaration/body traversal so an artifact's declaration and its producer receive consistent
//! treatment, and the entire per-function scope is dropped on function exit so no allowance or
//! cache can leak across bodies. The walk covers stored blocks, including unreachable ones; it
//! does not perform dead-code elimination.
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
mod state;

use dead_artifact::{dead_fold_artifact_slots, is_fold_artifact_type};
use dead_const_copy::{dead_non_kernel_scalar_const_slots, is_non_kernel_scalar_layout};
use state::{
    ClassifierMachine, DeviceFunctionScope, ExecutionForm, FunctionHeaderFacts, LaneParam,
    LaneParamTable, NarrowSlots, SlotExemptions, TensorEntryPolicy, TerminatorEdgeDecision,
    TerminatorEdgeKind, ThrowChannel, WholeTensorShiftSlots, place_base_slot,
};

use super::roles::MirDeviceContext;
use crate::Lowerability;
use crate::class_param::ClassParamUse;
use crate::literal_indexed_access::{LiteralIndexedAccessPlan, MirSlot};
use crate::visit::MirVisitor;
use crate::{
    MirAggregate, MirAggregateKind, MirCollectionOp, MirConstant, MirDeviceViewElement,
    MirFunction, MirIntrinsic, MirLayoutKind, MirLayoutTable, MirLiftOp, MirLocal, MirOperand,
    MirParam, MirPlace, MirProjection, MirRuntimeCall, MirScalarLayout, MirStatement,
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
const SHAPE_FAILABLE_DEVICE_FN: &str = "failable device function";
const SHAPE_DEVICE_FUNCTION_CALL: &str = "device function call";
const SHAPE_KERNEL_RUNTIME_CALL: &str = "kernel runtime call";
const SHAPE_KERNEL_AGGREGATE_CONSTRUCT: &str = "kernel aggregate construct";
const SHAPE_KERNEL_TENSOR_VIEW_OP: &str =
    "kernel tensor view operation requires explicit materialize";
const SHAPE_TRY_CALL: &str = "try_call";
const SHAPE_RETURN_ERROR_DEVICE_TERMINATOR: &str = "return_error device terminator";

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
                collect_statement_reduction_terms(statement, &mut terms);
            }
        }
    }
    terms
}

/// Inspect one statement for `FilumReduce` or `Scan` helper function constants.
fn collect_statement_reduction_terms(
    statement: &MirStatement,
    terms: &mut handroll::FxHashSet<crate::MirFunctionId>,
) {
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        return;
    };
    if let MirIntrinsic::ThreadReduce(thread) = &call.intrinsic {
        collect_filum_reduce_terms(thread, &call.args, terms);
    } else if let MirIntrinsic::Scan(scan) = &call.intrinsic {
        collect_scan_terms(scan, &call.args, terms);
    }
}

/// Collect the optional term helper and any grouped key helpers from a `FilumReduce` call.
fn collect_filum_reduce_terms(
    thread: &crate::MirFilumReduceOp,
    args: &[MirOperand],
    terms: &mut handroll::FxHashSet<crate::MirFunctionId>,
) {
    let group_operands = match &thread.group {
        Some(group) => checked_group_operand_count(group.keys.iter().map(|key| key.captures)),
        None => Some(0),
    };
    let Some(group_operands) = group_operands else {
        return;
    };
    let Some(group_start) = args.len().checked_sub(group_operands) else {
        return;
    };
    // Grouping operands are a suffix; a reduction term function, when present, precedes it.
    // Capture counts locate helpers without guessing from symbol names.
    if thread.term_captures.is_some()
        && let Some(position) = group_start.checked_sub(1)
        && let Some(term) = function_constant_at(args, position)
    {
        terms.insert(term);
    }
    if let Some(group) = &thread.group {
        collect_group_helper_functions(
            args,
            group_start,
            group.keys.iter().map(|key| key.captures),
            terms,
        );
    }
}

/// Collect the term helper and any grouped axis helpers from a `Scan` call.
fn collect_scan_terms(
    scan: &crate::MirScanOp,
    args: &[MirOperand],
    terms: &mut handroll::FxHashSet<crate::MirFunctionId>,
) {
    let group_operands = match &scan.group {
        Some(group) => checked_group_operand_count(group.axes.iter().map(|axis| axis.captures)),
        None => Some(0),
    };
    let Some(group_operands) = group_operands else {
        return;
    };
    let Some(group_start) = args.len().checked_sub(group_operands) else {
        return;
    };
    let Ok(term_captures) = usize::try_from(scan.term_captures) else {
        return;
    };
    // A scan's initial operand and term captures precede its term function constant.
    let Some(term_position) = 1_usize.checked_add(term_captures) else {
        return;
    };
    if term_position < group_start
        && let Some(term) = function_constant_at(args, term_position)
    {
        terms.insert(term);
    }
    if let Some(group) = &scan.group {
        collect_group_helper_functions(
            args,
            group_start,
            group.axes.iter().map(|axis| axis.captures),
            terms,
        );
    }
}

/// Sum each group entry's capture count plus its trailing helper operand using checked arithmetic.
/// `None` means a capture count cannot fit `usize` or the running total overflowed.
fn checked_group_operand_count(captures: impl IntoIterator<Item = u32>) -> Option<usize> {
    captures.into_iter().try_fold(0_usize, |count, captures| {
        count.checked_add(usize::try_from(captures).ok()?.checked_add(1)?)
    })
}

/// Walk a contiguous suffix of `(captures..., helper_fn)` segments starting at `group_start` and
/// record every helper function constant found.
fn collect_group_helper_functions(
    args: &[MirOperand],
    group_start: usize,
    captures: impl IntoIterator<Item = u32>,
    terms: &mut handroll::FxHashSet<crate::MirFunctionId>,
) {
    let mut position = group_start;
    for capture_count in captures {
        let Ok(capture_count) = usize::try_from(capture_count) else {
            continue;
        };
        let Some(function_position) = position.checked_add(capture_count) else {
            continue;
        };
        if let Some(helper) = function_constant_at(args, function_position) {
            terms.insert(helper);
        }
        if let Some(next_position) = function_position.checked_add(1) {
            position = next_position;
        }
    }
}

/// Extract a function constant from `args[index]`, or `None` when out of range or non-function.
fn function_constant_at(args: &[MirOperand], index: usize) -> Option<crate::MirFunctionId> {
    if let Some(MirOperand::Constant(MirConstant::Function(id))) = args.get(index) {
        Some(*id)
    } else {
        None
    }
}

/// Name a rejected collection operation, or return `conversio` for conversions. The empty string
/// means retain the generic runtime-call shape for another intrinsic family.
fn runtime_call_op_name(intrinsic: &MirIntrinsic) -> String {
    match intrinsic {
        // The math runtime calls are named by their source spelling, not the
        // variant Debug, so a gap reads `kernel runtime call tensor expm1`,
        // never `TensorMath(Expm1)`: the operation name must survive to the
        // source-facing refusal unchanged.
        MirIntrinsic::Collection(MirCollectionOp::TensorMath2(function)) => {
            format!("tensor {}", function.name())
        }
        MirIntrinsic::Collection(MirCollectionOp::TensorMath(function)) => {
            format!("tensor {}", function.name())
        }
        MirIntrinsic::Collection(MirCollectionOp::ScalarMath(function)) => {
            format!("scalar {}", function.name())
        }
        MirIntrinsic::Collection(MirCollectionOp::SinCos) => "scalar sincos".to_owned(),
        MirIntrinsic::Collection(MirCollectionOp::Hypot) => "scalar hypot".to_owned(),
        MirIntrinsic::Collection(MirCollectionOp::Atan2) => "scalar atan2".to_owned(),
        MirIntrinsic::Collection(op) => format!("{op:?}"),
        MirIntrinsic::Convert(_) => "conversio".to_owned(),
        MirIntrinsic::ScaledContraction(_) => "scaled contraction".to_owned(),
        MirIntrinsic::RoutedContraction(_) => "routed contraction".to_owned(),
        MirIntrinsic::DeviceBlock(_)
        | MirIntrinsic::Assert
        | MirIntrinsic::FormatString { .. }
        | MirIntrinsic::FormatValue { .. }
        | MirIntrinsic::CharClassification(_)
        | MirIntrinsic::TextBytesView
        | MirIntrinsic::Atomic(_)
        | MirIntrinsic::Panic
        | MirIntrinsic::Provider(_)
        | MirIntrinsic::ChannelOpen
        | MirIntrinsic::ChannelSetOpener
        | MirIntrinsic::Channel(_)
        | MirIntrinsic::ReadAll
        | MirIntrinsic::Suspend
        | MirIntrinsic::GpuBuiltin(_)
        | MirIntrinsic::CursorStream(_)
        | MirIntrinsic::Gradient(_)
        | MirIntrinsic::TypeCheck(_)
        | MirIntrinsic::TensorShapeCheck(_)
        | MirIntrinsic::TensorShapeSize(_)
        | MirIntrinsic::ThreadReduce(_)
        | MirIntrinsic::Scan(_)
        | MirIntrinsic::Duplicate
        | MirIntrinsic::TensorLift(_)
        | MirIntrinsic::Pow
        | MirIntrinsic::TensorEdgePolicy(_)
        | MirIntrinsic::VectorOp(_)
        | MirIntrinsic::EligibilityScope(_)
        | MirIntrinsic::Abort
        | MirIntrinsic::Complex(_)
        | MirIntrinsic::WordBit(_)
        | MirIntrinsic::HostLaneLaunch(_)
        | MirIntrinsic::TensorPermute(_)
        | MirIntrinsic::ShapedCompare(_) => String::new(),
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
    run_classifier(validated, device, TensorEntryPolicy::DeviceResidentOnly)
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
    run_classifier(validated, device, TensorEntryPolicy::AllowHostOwnedEntry)
}

/// Execute one shared classification pass under the selected tensor-entry policy.
fn run_classifier(
    validated: &ValidatedMir<'_>,
    device: &MirDeviceContext,
    entry_policy: TensorEntryPolicy,
) -> Lowerability {
    let mut classifier = DeviceSafeClassifier::new(
        validated.validation(),
        device,
        entry_policy,
        reduction_term_functions(validated.program()),
    );
    classifier.visit_program(validated.program());
    classifier.finish()
}

/// Result of attempting to instantiate field rows for an applied generic class parameter.
enum AppliedClassFields {
    NotApplied,
    Instantiated(Vec<(radix_lexer::Symbol, MirType)>),
    MissingSchema,
}

/// Visitor wrapper pairing immutable validation/program context with the pure
/// [`ClassifierMachine`]. Function walks do not recurse into callees.
struct DeviceSafeClassifier<'a> {
    /// Validation context and arenas from the same proof token being classified.
    validation: &'a MirValidationContext<'a>,
    /// Caller-supplied selection and metadata; not inferred from shader stage or source presence.
    device: &'a MirDeviceContext,
    /// Program-wide term and grouping helpers found by `reduction_term_functions`.
    reduction_terms: handroll::FxHashSet<crate::MirFunctionId>,
    /// Pure scope lifecycle, execution-form capabilities, slot exemptions, and gap accumulator.
    machine: ClassifierMachine<ClassParamUse, MirStructLayout, LiteralIndexedAccessPlan>,
}

impl<'a> DeviceSafeClassifier<'a> {
    /// Start a classification run with the given tensor-entry policy and discovered helper set.
    fn new(
        validation: &'a MirValidationContext<'a>,
        device: &'a MirDeviceContext,
        entry_policy: TensorEntryPolicy,
        reduction_terms: handroll::FxHashSet<crate::MirFunctionId>,
    ) -> Self {
        Self {
            validation,
            device,
            reduction_terms,
            machine: ClassifierMachine::new(entry_policy),
        }
    }

    /// Borrow the semantic type table from the shared validation context.
    fn types(&self) -> &'a TypeTable {
        self.validation.types.as_table()
    }

    /// Borrow the physical layout table from the shared validation context.
    fn layouts(&self) -> &'a MirLayoutTable {
        &self.validation.layouts
    }

    /// Consume accumulated gaps into the final lowerability verdict.
    fn finish(self) -> Lowerability {
        self.machine.finish()
    }

    /// Build the complete, immutable per-function classification scope for one selected device
    /// function before entering it. Performs zero mutations to `self.machine`.
    fn build_function_scope(
        &self,
        function: &MirFunction,
    ) -> DeviceFunctionScope<ClassParamUse, MirStructLayout, LiteralIndexedAccessPlan> {
        let structurized_cfg = crate::structurize::structurize_duplicating_tails(function).is_ok();
        let single_lane = is_structurizable_single_lane(function, self.validation);
        let pointwise_class_copy = crate::device_copy_into::pointwise_class_copy(function);
        let lane_form = is_structurizable_lane_form(function)
            || (self.reduction_terms.contains(&function.id) && structurized_cfg)
            || pointwise_class_copy.is_some();
        let execution_form =
            ExecutionForm::from_predicates(lane_form, single_lane, structurized_cfg, || {
                self.build_lane_param_table(function)
            });
        let narrow_slots = self.collect_narrow_slots(function);
        let exemptions = self.collect_slot_exemptions(function);
        DeviceFunctionScope {
            execution_form,
            narrow_slots,
            exemptions,
            pointwise_class_copy,
        }
    }

    /// Build the lane-form parameter table for a `LaneForm` function. Each parameter local ID
    /// receives at most one mutually exclusive classification (`Class`, `Record`, or `RecordView`).
    fn build_lane_param_table(
        &self,
        function: &MirFunction,
    ) -> LaneParamTable<ClassParamUse, MirStructLayout> {
        let mut class_uses =
            crate::class_param::collect_class_param_uses(function, self.validation);
        let mut table = LaneParamTable::default();
        for param in &function.params {
            if let Some(entry) = self.classify_lane_param(param, &mut class_uses) {
                table.insert(param.local, entry);
            }
        }
        table
    }

    /// Classify one lane-form parameter into its mutually exclusive `Class`, `Record`, or
    /// `RecordView` entry, if it resolves.
    fn classify_lane_param(
        &self,
        param: &MirParam,
        class_uses: &mut FxHashMap<MirLocalId, ClassParamUse>,
    ) -> Option<LaneParam<ClassParamUse, MirStructLayout>> {
        if let Some(use_info) = class_uses.remove(&param.local) {
            let uniform_layout = (!use_info.uniform_fields.is_empty())
                .then(|| {
                    crate::resolve_struct_uniform_layout(
                        param.ty,
                        self.validation,
                        &use_info.uniform_fields,
                    )
                    .ok()
                })
                .flatten();
            return Some(LaneParam::Class {
                use_info,
                uniform_layout,
            });
        }
        if param.mode == crate::MirParamMode::MutRef {
            return None;
        }
        if matches!(self.types().get(param.ty.semantic_id()), Type::Record(_)) {
            return resolve_struct_layout(param.ty, self.validation)
                .ok()
                .map(LaneParam::Record);
        }
        self.resolve_record_view_param_layout(param.ty)
            .map(LaneParam::RecordView)
    }

    /// Resolve a record-element device-view parameter's structural element layout, if applicable.
    fn resolve_record_view_param_layout(&self, ty: MirType) -> Option<MirStructLayout> {
        let layout = self.layouts().layout_for_type(ty).ok()?;
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            return None;
        };
        let MirDeviceViewElement::Record(record_ty) = view.element else {
            return None;
        };
        resolve_struct_layout(MirType::semantic(record_ty), self.validation).ok()
    }

    /// Collect all declared `f16`, `i8`, and `u8` local and temp slots for `function`.
    fn collect_narrow_slots(&self, function: &MirFunction) -> NarrowSlots {
        let locals = function
            .locals
            .iter()
            .filter(|local| self.is_narrow_ty(local.ty))
            .map(|local| local.id)
            .collect();
        let temps = function
            .temps
            .iter()
            .filter(|temp| self.is_narrow_ty(temp.ty))
            .map(|temp| temp.id)
            .collect();
        NarrowSlots { locals, temps }
    }

    /// Compute all non-runtime carrier exemptions for `function` before declaration traversal.
    fn collect_slot_exemptions(
        &self,
        function: &MirFunction,
    ) -> SlotExemptions<LiteralIndexedAccessPlan> {
        // ReturnError operands are skipped only after all throws fit the constant-text fault ABI.
        // ConstantText { slots: [] } is meaningful for a text-error function with no throws.
        let throw_channel = match crate::abi::throw_sites(function, self.types()) {
            Some(sites) => ThrowChannel::ConstantText {
                slots: sites
                    .into_iter()
                    .filter_map(|site| site.slot.as_ref().map(place_base_slot))
                    .collect(),
            },
            None => ThrowChannel::Disallowed,
        };
        let mut shift_views = WholeTensorShiftSlots::default();
        if let Ok(Some(views)) =
            crate::kernel_shift_view::whole_tensor_shift_views(function, self.validation)
        {
            for view in views {
                for slot in view.offset_storage {
                    shift_views.offset_storage.push(place_base_slot(&slot));
                }
                shift_views
                    .shifted_slots
                    .push(place_base_slot(&view.shifted));
                shift_views.view_slots.push(place_base_slot(&view.result));
            }
        }
        SlotExemptions {
            result_aggregation:
                crate::device::result_aggregation::multi_output_result_aggregation_slots(
                    function,
                    self.types(),
                ),
            dead_fold_artifacts: dead_fold_artifact_slots(function, self.types()),
            dead_const_copies: dead_non_kernel_scalar_const_slots(function, self.layouts()),
            literal_indexed_access: LiteralIndexedAccessPlan::for_function(function, self.types()),
            shift_views,
            throw_channel,
        }
    }

    /// Check function header obligations, return type, and error type in deterministic order.
    fn check_function_header_and_channels(&mut self, function: &MirFunction) {
        let check_error_ty = self.machine.check_function_header(FunctionHeaderFacts {
            is_async_or_generator: function.is_async || function.is_generator,
            block_count: function.blocks.len(),
            has_error_ty: function.error_ty.is_some(),
        });
        self.classify_return_type(function.return_ty);
        if check_error_ty && let Some(error_ty) = function.error_ty {
            self.check_device_type(error_ty);
        }
    }

    /// Check a device function's return type. Non-empty tuple returns check each flattened element;
    /// struct and record returns are refused even in lane form; all other types use
    /// `check_device_type`'s exhaustive `Type` classification.
    fn classify_return_type(&mut self, return_ty: MirType) {
        let semantic = self.types().get(return_ty.semantic_id());
        if let Type::Tuple(elements) = semantic
            && !elements.is_empty()
        {
            for element in elements {
                self.check_device_type(MirType::semantic(*element));
            }
            return;
        }
        if matches!(semantic, Type::Struct(_) | Type::Record(_)) {
            self.machine
                .record_policy(format!("device aggregate value type {semantic:?}"));
            return;
        }
        self.check_device_type(return_ty);
    }

    /// Recognize two-argument numeric minimum/maximum calls for lane-form admission. Checks the
    /// return's semantic scalar family, leaving argument typing to prior MIR validation.
    fn is_scalar_extremum(&self, call: &MirRuntimeCall) -> bool {
        matches!(
            call.intrinsic,
            MirIntrinsic::Collection(MirCollectionOp::Minimum | MirCollectionOp::Maximum)
        ) && call.args.len() == 2
            && matches!(
                self.types().get(call.return_ty.semantic_id()),
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                    | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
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
            && crate::is_d64_type(conversion.source_ty, self.types())
            && crate::is_d64_type(conversion.target_ty, self.types())
    }

    /// Recognize plain scalar conversions with one argument, no store site, recovery, or
    /// parameters. Bits values are admitted here so target emitters can validate their supported
    /// reinterpretation pairs; this shared predicate does not guarantee a target supports the pair.
    fn is_plain_scalar_conversion(&self, call: &MirRuntimeCall) -> bool {
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return false;
        };
        conversion.store.is_none()
            && conversion.recovery.is_none()
            && conversion.params.is_empty()
            && call.args.len() == 1
            && self.is_plain_scalar_conversion_ty(conversion.source_ty)
            && self.is_plain_scalar_conversion_ty(conversion.target_ty)
    }

    /// Whether `ty` belongs to the scalar/bits family admitted by plain scalar conversions.
    fn is_plain_scalar_conversion_ty(&self, ty: MirType) -> bool {
        matches!(
            self.types().get(ty.semantic_id()),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                | Type::Bits(_)
                | Type::Pages { .. }
        )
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
            && crate::is_d64_type(conversion.source_ty, self.types())
            && !crate::is_d64_type(conversion.target_ty, self.types())
            && matches!(
                self.types().get(conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Int | Primitive::Signed)
                    | Type::SizedNumeric(Primitive::Int, _)
            )
    }

    /// A hinted f32-to-i64 conversion is checked further by the lane emitter,
    /// which resolves the hint and refuses unsupported rounding modes.
    fn is_f32_i64_conversion(&self, call: &MirRuntimeCall) -> bool {
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return false;
        };
        call.args.len() == 1
            && conversion.store.is_none()
            && conversion.recovery_block.is_none()
            && conversion.params.len() == 1
            && matches!(
                self.types().get(conversion.source_ty.semantic_id()),
                Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
            )
            && matches!(
                self.types().get(conversion.target_ty.semantic_id()),
                Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64)
            )
    }

    /// Classify semantic value families before checking their physical layouts. Unresolved types
    /// produce layout gaps; host-only and unhandled aggregate families produce policy gaps.
    /// Lane-local structs use field-wise value checks rather than the parameter memory-layout law.
    fn check_device_type(&mut self, ty: MirType) {
        if let Some(member) = self.types().binary_float_pair_member(ty.semantic_id()) {
            self.check_device_type(MirType::semantic(member));
            return;
        }
        let semantic = self.types().get(ty.semantic_id()).clone();
        match semantic {
            Type::Primitive(Primitive::Bool | Primitive::Void | Primitive::Never)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::Alias(_, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Bits(_)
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
                self.machine.record_layout(SHAPE_UNRESOLVED_TYPE);
            }
            Type::TensorEdgePolicy(_) => {
                self.machine
                    .record_policy("tensor edge-policy marker is not a runtime value type");
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::DecimalBits(_)) => {
                self.machine
                    .record_policy(format!("device host value type {semantic:?}"));
            }
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int, _) => {
                self.check_device_layout(ty);
            }
            // These runtime families lack a shared device lowering, including policy-bearing
            // numeric cells. A plausible scalar layout must not silently admit host semantics.
            Type::Primitive(
                Primitive::String
                | Primitive::Ascii
                | Primitive::Bytes
                | Primitive::Regex
                | Primitive::Match
                | Primitive::Json
                | Primitive::Value
                | Primitive::Unknown
                | Primitive::Instant
                | Primitive::Unsigned
                | Primitive::Decimal,
            )
            | Type::Rational
            | Type::SizedInstant(_)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedNumeric(_, _) => {
                self.machine
                    .record_policy(format!("device host value type {semantic:?}"));
            }
            Type::Array(inner) if self.is_vector_surrogate_element(inner) => {
                self.machine.record_policy(SHAPE_DEVICE_VECTOR_SURROGATE);
            }
            // Local structs are scalarized values; ABI parameter layout restrictions do not apply.
            Type::Struct(_) if self.machine.allows_lane_form() => {
                self.check_genus_local_type(ty);
            }
            // Structural records are lane-form aggregates too: the shared resolver is the
            // whole check, and a refusal keeps its named reason. Outside lane form the
            // aggregate refusal below still applies, and record returns are refused by name
            // before this arm is ever reached.
            Type::Record(_) if self.machine.allows_lane_form() => {
                if let Err(refusal) = resolve_struct_layout(ty, self.validation) {
                    self.machine
                        .record_layout(format!("kernel record layout: {}", refusal.reason()));
                }
            }
            Type::Array(_)
            | Type::Tuple(_)
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::AsyncCursor(_, _)
            | Type::Cursor(_)
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::Heap { .. }
            | Type::Sparse(_, _)
            | Type::Range(..)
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
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Struct(_)
            | Type::Space(_)
            | Type::Field { .. }
            | Type::Point(_) => {
                self.machine
                    .record_policy(format!("device aggregate value type {semantic:?}"));
            }
            Type::Primitive(Primitive::None) => {
                self.machine.record_policy(SHAPE_DEVICE_NIHIL_VALUE);
            }
        }
    }

    /// Check an already admitted semantic type against the carried physical representation.
    /// `f16`, `bf16`, `f32`, `f64`, `i32`, `u32`, and `bool` scalars pass without a CFG allowance,
    /// as do void and never layouts. `i64`, `u64`, and `d64` additionally require a structurizable
    /// lane or single-lane form. `i16` and `u16` require lane form; `i8` and `u8` require
    /// lane form with at least one resolved struct/record-view parameter. Other scalars remain
    /// layout gaps. Register vectors, matrices, and device views have separate bounds; atomic
    /// values, aggregates, and opaque layouts remain explicit gaps. None of these checks asserts
    /// native target support.
    fn check_device_layout(&mut self, ty: MirType) {
        let layout = match self.layouts().layout_for_type(ty) {
            Ok(layout) => layout,
            Err(error) => {
                self.machine.record_layout(error.message);
                return;
            }
        };
        match layout.kind {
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
            ) if self.machine.allows_lane_scalars() => {}
            // Narrow field loads can be moved and converted, but check_narrow_arithmetic
            // separately forbids computing at their storage width. Target-native load support
            // is checked later.
            MirLayoutKind::Scalar(MirScalarLayout::I8 | MirScalarLayout::U8)
                if self.machine.allows_narrow_i8_u8() => {}
            MirLayoutKind::Scalar(MirScalarLayout::I16 | MirScalarLayout::U16)
                if self.machine.allows_lane_form() => {}
            // Name every unhandled scalar, including arbitrary-precision values, rather than
            // guessing an emulated representation.
            MirLayoutKind::Scalar(scalar) => {
                self.machine
                    .record_layout(format!("kernel scalar layout {}", scalar.spelling()));
            }
            MirLayoutKind::Aggregate(_) => {
                self.machine.record_layout(SHAPE_KERNEL_AGGREGATE_LAYOUT);
            }
            MirLayoutKind::DeviceView(view) => self.check_device_view(view),
            MirLayoutKind::DeviceVector(vector) => self.check_device_vector(vector),
            MirLayoutKind::DeviceMatrix(matrix) => self.check_device_matrix(matrix),
            MirLayoutKind::Atomic(atomic) => {
                self.machine.record_policy(format!(
                    "kernel atomic value type {}",
                    atomic.element.spelling()
                ));
            }
            MirLayoutKind::PackedNumeric(packed) => {
                self.machine
                    .record_policy(packed.unsupported_execution_issue());
            }
            MirLayoutKind::OpaqueHandle => {
                self.machine.record_layout(SHAPE_KERNEL_OPAQUE_LAYOUT);
            }
        }
    }

    /// Check register-vector width and scalar element bounds.
    fn check_device_vector(&mut self, vector: crate::MirDeviceVectorLayout) {
        if !(DEVICE_VECTOR_MIN_WIDTH..=DEVICE_VECTOR_MAX_WIDTH).contains(&vector.width) {
            self.machine
                .record_layout(format!("kernel vector width {}", vector.width));
            return;
        }
        if !is_device_vector_element(vector.element) {
            self.machine.record_layout(format!(
                "kernel vector element {}",
                vector.element.spelling()
            ));
        }
    }

    /// Check register-matrix dimension and scalar element bounds.
    fn check_device_matrix(&mut self, matrix: crate::MirDeviceMatrixLayout) {
        if !(DEVICE_MATRIX_MIN_DIM..=DEVICE_MATRIX_MAX_DIM).contains(&matrix.rows)
            || !(DEVICE_MATRIX_MIN_DIM..=DEVICE_MATRIX_MAX_DIM).contains(&matrix.columns)
        {
            self.machine
                .record_layout(format!("kernel matrix {}x{}", matrix.rows, matrix.columns));
            return;
        }
        if !is_device_matrix_element(matrix.element) {
            self.machine.record_layout(format!(
                "kernel matrix element {}",
                matrix.element.spelling()
            ));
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
            self.machine.record_policy(SHAPE_KERNEL_SPARSE_STORAGE);
            return;
        }
        let host_owned_entry = self.machine.allows_host_owned_tensor_entry()
            && view.storage == MirTensorStorageLayout::HostOwned
            && view.locus == MirTensorLocusLayout::Host;
        if host_owned_entry {
            return;
        }
        if view.storage != MirTensorStorageLayout::DeviceHandle
            || view.locus != MirTensorLocusLayout::Device
        {
            self.machine.record_policy(SHAPE_KERNEL_HOST_TENSOR_STORAGE);
            return;
        }
        if !view.row_major || !view.contiguous || view.offset_elements != 0 {
            self.machine
                .record_layout("kernel dense tensor view layout");
            return;
        }
        if view.rank != 1 {
            self.machine
                .record_layout(format!("kernel device view rank {}", view.rank));
            return;
        }
        self.check_device_view_element(view.element);
    }

    /// Check the element payload of an already validated dense rank-one device view.
    fn check_device_view_element(&mut self, element: MirDeviceViewElement) {
        match element {
            MirDeviceViewElement::Scalar(scalar) => {
                if !is_device_view_scalar_element(scalar) {
                    self.machine
                        .record_layout(format!("kernel device view element {}", scalar.spelling()));
                }
            }
            MirDeviceViewElement::Vector(vector) => {
                if !is_device_view_vector(vector) || !is_device_vector_element(vector.element) {
                    self.machine.record_layout(format!(
                        "kernel vector-element device view width {} element {}",
                        vector.width,
                        vector.element.spelling()
                    ));
                }
            }
            // Packed views use word-cell storage; target lowering is checked separately.
            MirDeviceViewElement::PackedInt { .. } => {}
            MirDeviceViewElement::Record(record_ty) => {
                if let Err(refusal) =
                    resolve_struct_layout(MirType::semantic(record_ty), self.validation)
                {
                    // Preserve the struct resolver's reason instead of replacing it with an opaque
                    // element error.
                    self.machine
                        .record_layout(format!("kernel device view element: {}", refusal.reason()));
                }
            }
        }
    }

    /// Whether layout resolution identifies a narrow storage scalar; lookup failure is false.
    fn is_narrow_ty(&self, ty: MirType) -> bool {
        matches!(
            self.layouts().layout_for_type(ty).map(|layout| layout.kind),
            Ok(MirLayoutKind::Scalar(
                MirScalarLayout::F16
                    | MirScalarLayout::I8
                    | MirScalarLayout::U8
                    | MirScalarLayout::I16
                    | MirScalarLayout::U16
            ))
        )
    }

    /// Recognize narrow slots or narrow fields of resolved parameter layouts. Constants and
    /// value-ID operands return false: this is not a general provenance analysis. The result type
    /// check in `check_narrow_arithmetic` catches narrow-typed computations independently.
    fn is_narrow_operand(&self, operand: &MirOperand) -> bool {
        let Some(scope) = self.machine.active_scope() else {
            return false;
        };
        match operand {
            MirOperand::Temp(temp) => scope.narrow_slots.contains_temp(*temp),
            MirOperand::Place(place) if place.projections.is_empty() => {
                scope.narrow_slots.contains_base(&place.base)
            }
            MirOperand::Place(place) => self.is_narrow_projected_place(place),
            MirOperand::Value(_) | MirOperand::Constant(_) => false,
        }
    }

    /// Whether a projected place reads a narrow leaf field from a resolved lane parameter.
    fn is_narrow_projected_place(&self, place: &MirPlace) -> bool {
        let Some(lane_param) = self
            .machine
            .lane_params()
            .and_then(|params| params.for_place(place))
        else {
            return false;
        };
        match lane_param {
            LaneParam::RecordView(layout) => {
                // Record-element views read `[index, field]`; the first named field names the
                // row's leaf.
                first_field_projection(&place.projections).is_some_and(|name| {
                    layout.fields.iter().any(|candidate| {
                        candidate.name == name && is_narrow_view_element(candidate.element)
                    })
                })
            }
            LaneParam::Class {
                uniform_layout: Some(layout),
                ..
            }
            | LaneParam::Record(layout) => {
                // Genus and record parameters read named field chains; a chain's leaf can sit
                // inside a nested record layout.
                self.parameter_chain_leaf(&layout.fields, &place.projections)
                    .is_some_and(is_narrow_view_element)
            }
            LaneParam::Class {
                uniform_layout: None,
                ..
            } => false,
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
            MirValueKind::Operand(_)
            | MirValueKind::Closure(_)
            | MirValueKind::Option(_)
            | MirValueKind::TensorExtent { .. } => return,
        };
        if narrow || self.is_narrow_ty(value.ty) {
            self.machine.record_policy(SHAPE_KERNEL_NARROW_ARITHMETIC);
        }
    }

    /// Identify arrays of `f32` for a specific refusal asking for an explicit vector fact. An
    /// array's element type alone cannot establish register-vector width or representation.
    fn is_vector_surrogate_element(&self, inner: TypeId) -> bool {
        matches!(
            self.types().get(inner),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        )
    }

    /// Admit structural records (`Type::Record`, read-only packed) and flattened nominal class
    /// parameters (`Type::Struct`, both read-only and `mut`, with dead-field stripping).
    fn check_genus_param(&mut self, param: &MirParam) {
        let Some(def_id) = crate::class_param::struct_def_of_type(param.ty, self.validation) else {
            self.check_record_param(param);
            return;
        };
        let Some(rows) = self.resolve_class_param_field_rows(param.ty, def_id) else {
            return;
        };
        let Some(use_info) = self.class_param_use_for_local(param.local) else {
            return;
        };
        self.check_class_param_live_fields(param.ty, &rows, &use_info);
    }

    /// Check a read-only structural-record parameter in lane form.
    fn check_record_param(&mut self, param: &MirParam) {
        if param.mode == crate::MirParamMode::MutRef {
            self.machine.record_policy(SHAPE_GENUS_PARAM_MUTABLE);
        } else if let Err(refusal) = resolve_struct_layout(param.ty, self.validation) {
            self.machine
                .record_layout(format!("{SHAPE_GENUS_PARAM}: {}", refusal.reason()));
        }
    }

    /// Validate nominal class parameter metadata (opaque, generic application, field schema,
    /// non-empty) and return its concrete `(name, field_ty)` rows. Records the exact refusal gap
    /// and returns `None` on failure.
    fn resolve_class_param_field_rows(
        &mut self,
        param_ty: MirType,
        def_id: radix_hir::DefId,
    ) -> Option<Vec<(radix_lexer::Symbol, MirType)>> {
        if self.validation.opaque_structs.contains(&def_id) {
            self.record_genus_param_refusal(crate::StructLayoutRefusal::OpaqueClass);
            return None;
        }
        // Declared generic parameters are expected on a specialized application: its own
        // arguments bind them, and the field types below instantiate per application. Only
        // an unapplied generic genus stays refused.
        let instantiated_fields = match self.resolve_applied_class_fields(param_ty) {
            AppliedClassFields::NotApplied => None,
            AppliedClassFields::Instantiated(pairs) => Some(pairs),
            AppliedClassFields::MissingSchema => return None,
        };
        if instantiated_fields.is_none()
            && self
                .validation
                .struct_type_params
                .get(&def_id)
                .is_some_and(|params| !params.is_empty())
        {
            self.record_genus_param_refusal(crate::StructLayoutRefusal::Generic);
            return None;
        }
        let (Some(order), Some(fields)) = (
            self.validation.struct_field_order.get(&def_id),
            self.validation.struct_fields.get(&def_id),
        ) else {
            self.record_genus_param_refusal(crate::StructLayoutRefusal::UnknownFields);
            return None;
        };
        if instantiated_fields.is_none() && order.is_empty() {
            self.record_genus_param_refusal(crate::StructLayoutRefusal::EmptyClass);
            return None;
        }
        let rows = match instantiated_fields {
            Some(pairs) => pairs,
            None => order
                .iter()
                .filter_map(|name| fields.get(name).map(|ty| (*name, *ty)))
                .collect(),
        };
        Some(rows)
    }

    /// Resolve instantiated field pairs for an applied class parameter, recording
    /// `UnknownFields` when an applied generic class cannot be instantiated.
    fn resolve_applied_class_fields(&mut self, param_ty: MirType) -> AppliedClassFields {
        let Some(applied) = crate::class_param::applied_class_of_type(param_ty, self.validation)
        else {
            return AppliedClassFields::NotApplied;
        };
        if applied.args.is_none() {
            return AppliedClassFields::NotApplied;
        }
        if let Some(pairs) = crate::class_param::applied_class_field_types(applied, self.validation)
        {
            AppliedClassFields::Instantiated(pairs)
        } else {
            self.record_genus_param_refusal(crate::StructLayoutRefusal::UnknownFields);
            AppliedClassFields::MissingSchema
        }
    }

    /// Record one `device genus parameter: <reason>` layout gap.
    fn record_genus_param_refusal(&mut self, refusal: crate::StructLayoutRefusal) {
        self.machine
            .record_layout(format!("{SHAPE_GENUS_PARAM}: {}", refusal.reason()));
    }

    /// Clone the cached `ClassParamUse` for `local` when the active lane table holds one.
    fn class_param_use_for_local(&self, local: MirLocalId) -> Option<ClassParamUse> {
        let lane_param = self.machine.lane_params()?.get(local)?;
        match lane_param {
            LaneParam::Class { use_info, .. } => Some(use_info.clone()),
            LaneParam::Record(_) | LaneParam::RecordView(_) => None,
        }
    }

    /// Check live tensor/uniform fields and the combined packed uniform layout for a class
    /// parameter.
    fn check_class_param_live_fields(
        &mut self,
        param_ty: MirType,
        rows: &[(radix_lexer::Symbol, MirType)],
        use_info: &ClassParamUse,
    ) {
        for &(name, field_ty) in rows {
            if !use_info.whole_used && !use_info.used_fields.contains(&name) {
                continue;
            }
            if crate::is_tensor_field_type(field_ty, self.validation) {
                self.check_device_type(field_ty);
            } else if let Err(refusal) =
                crate::resolve_struct_uniform_layout(param_ty, self.validation, &[name])
            {
                // A nested class field resolves recursively here: scalar-only
                // nesting is admitted, and a tensor anywhere inside it keeps the
                // resolver's named refusal.
                self.record_genus_param_refusal(refusal);
            }
        }
        if !use_info.uniform_fields.is_empty()
            && let Err(refusal) = crate::resolve_struct_uniform_layout(
                param_ty,
                self.validation,
                &use_info.uniform_fields,
            )
        {
            self.record_genus_param_refusal(refusal);
        }
    }

    /// Check fields of a scalarized local struct without requiring a packed parameter layout.
    /// Generic, opaque, empty, unknown-field, and nested-struct forms are refused. Other fields
    /// recurse through ordinary value-type checks, so a vector field can use register-vector
    /// admission even when its packed parameter representation would be unsuitable.
    fn check_genus_local_type(&mut self, ty: MirType) {
        let Type::Struct(def_id) = self.types().get(ty.semantic_id()).clone() else {
            return;
        };
        let validation = self.validation;
        if validation
            .struct_type_params
            .get(&def_id)
            .is_some_and(|params| !params.is_empty())
        {
            self.machine.record_policy(SHAPE_GENUS_LOCAL_GENERIC);
        }
        if validation.opaque_structs.contains(&def_id) {
            self.machine.record_policy(SHAPE_GENUS_LOCAL_OPAQUE);
        }
        let Some(order) = validation.struct_field_order.get(&def_id) else {
            self.machine.record_policy(SHAPE_GENUS_LOCAL_UNKNOWN_FIELDS);
            return;
        };
        if order.is_empty() {
            self.machine.record_policy(SHAPE_GENUS_LOCAL_EMPTY);
            return;
        }
        let Some(fields) = validation.struct_fields.get(&def_id) else {
            self.machine.record_policy(SHAPE_GENUS_LOCAL_UNKNOWN_FIELDS);
            return;
        };
        for name in order {
            let Some(field_ty) = fields.get(name).copied() else {
                self.machine.record_policy(SHAPE_GENUS_LOCAL_UNKNOWN_FIELDS);
                continue;
            };
            if matches!(self.types().get(field_ty.semantic_id()), Type::Struct(_)) {
                self.machine.record_policy(SHAPE_GENUS_LOCAL_NESTED);
            } else {
                self.check_device_type(field_ty);
            }
        }
    }

    /// Refuse every statement destination rooted at a cached structural-record parameter,
    /// scalar/vector uniform field, or non-writable class tensor field. Element writes through a
    /// `mut` tensor field under a `MutRef` class parameter are admitted.
    fn check_genus_write(&mut self, stmt: &MirStatement) {
        if let Some(shape) = self.genus_write_policy_gap(stmt) {
            self.machine.record_policy(shape);
        }
    }

    /// Pure policy check for a statement destination targeting a cached lane parameter.
    fn genus_write_policy_gap(&self, stmt: &MirStatement) -> Option<&'static str> {
        let place = statement_destination(stmt)?;
        let lane_param = self.machine.lane_params()?.for_place(place)?;
        match lane_param {
            LaneParam::Record(_) => Some(SHAPE_GENUS_PARAM_WRITE),
            LaneParam::RecordView(_) => None,
            LaneParam::Class { use_info, .. } => {
                class_param_write_policy_gap(use_info, &place.projections)
            }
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
            let at_end = depth + 1 == projections.len();
            match field.element {
                MirDeviceViewElement::Record(record_ty) if at_end => {
                    return Some(MirDeviceViewElement::Record(record_ty));
                }
                MirDeviceViewElement::Record(record_ty) => {
                    nested = Some(
                        resolve_struct_layout(MirType::semantic(record_ty), self.validation)
                            .ok()?,
                    );
                }
                MirDeviceViewElement::Vector(vector) => {
                    return vector_field_chain_leaf(vector, projections, depth);
                }
                MirDeviceViewElement::Scalar(scalar) => {
                    return at_end.then_some(MirDeviceViewElement::Scalar(scalar));
                }
                MirDeviceViewElement::PackedInt { bits, signed } => {
                    return at_end.then_some(MirDeviceViewElement::PackedInt { bits, signed });
                }
            }
        }
        None
    }

    /// Apply parameter-specific projection rules before the generic device projection set. Cached
    /// structs and records permit named field-chain reads that walk nested record layouts;
    /// record views permit an index plus field and optional index/lane suffix. Lane field places
    /// also have a scalarization allowance. Otherwise only index, proven index, vector lane, and
    /// matrix cell projections pass. Prior validation owns projection typing.
    fn check_place(&mut self, place: &MirPlace) {
        if let Some(shape) = self.place_policy_gap(place) {
            self.machine.record_policy(shape);
        }
    }

    /// Pure projection policy check for one place in the active device function.
    fn place_policy_gap(&self, place: &MirPlace) -> Option<&'static str> {
        if let Some(lane_param) = self
            .machine
            .lane_params()
            .and_then(|params| params.for_place(place))
        {
            return match lane_param {
                LaneParam::Class {
                    use_info,
                    uniform_layout,
                } => self.class_param_place_gap(
                    use_info,
                    uniform_layout.as_ref(),
                    &place.projections,
                ),
                LaneParam::Record(layout) => self.field_chain_place_gap(layout, &place.projections),
                LaneParam::RecordView(layout) => record_view_place_gap(layout, &place.projections),
            };
        }
        // Scalarized local fields use a direct field place or one vector-lane suffix. This is a
        // shape allowance; the validator, not this branch, establishes the base and field types.
        if self.machine.allows_lane_form()
            && is_scalarized_local_field_projection(&place.projections)
        {
            return None;
        }
        if place.projections.iter().all(is_generic_device_projection) {
            None
        } else {
            Some(SHAPE_DEVICE_PLACE_PROJECTION)
        }
    }

    /// Check projections rooted at a flattened class parameter.
    fn class_param_place_gap(
        &self,
        use_info: &ClassParamUse,
        uniform_layout: Option<&MirStructLayout>,
        projections: &[MirProjection],
    ) -> Option<&'static str> {
        let Some(MirProjection::Field(field)) = projections.first() else {
            return Some(SHAPE_GENUS_PARAM_PROJECTION);
        };
        if use_info.tensor_field(*field).is_some() {
            return (!is_valid_tensor_field_projections(&projections[1..]))
                .then_some(SHAPE_DEVICE_PLACE_PROJECTION);
        }
        uniform_layout.and_then(|layout| self.field_chain_place_gap(layout, projections))
    }

    /// Check a named field-chain projection against a resolved uniform or record layout.
    fn field_chain_place_gap(
        &self,
        layout: &MirStructLayout,
        projections: &[MirProjection],
    ) -> Option<&'static str> {
        self.parameter_chain_leaf(&layout.fields, projections)
            .is_none()
            .then_some(SHAPE_GENUS_PARAM_PROJECTION)
    }

    /// Whether an unread candidate can bypass assignment value classification. Requires an
    /// unprojected destination, no result-aggregation slot, a pure constant operand, and a value
    /// layout outside the baseline scalar set. A dead slot alone does not authorize expressions,
    /// place copies, runtime calls, or projected writes; those retain normal checks.
    fn is_dead_non_kernel_scalar_const_copy(&self, place: &MirPlace, value: &MirValue) -> bool {
        let Some(scope) = self.machine.active_scope() else {
            return false;
        };
        place.projections.is_empty()
            && !scope.exemptions.is_result_aggregation(&place.base)
            && scope.exemptions.dead_const_copies.contains(&place.base)
            && matches!(&value.kind, MirValueKind::Operand(MirOperand::Constant(_)))
            && is_non_kernel_scalar_layout(self.layouts(), value.ty)
    }

    /// Whether `value` is an operand copy from a recognized output-set result-aggregation carrier.
    fn is_result_aggregation_value(&self, value: &MirValue) -> bool {
        let Some(scope) = self.machine.active_scope() else {
            return false;
        };
        let MirValueKind::Operand(operand) = &value.kind else {
            return false;
        };
        match operand {
            MirOperand::Place(place) => scope.exemptions.is_result_aggregation(&place.base),
            MirOperand::Temp(temp) => scope.exemptions.result_aggregation.temps.contains(temp),
            MirOperand::Value(_) | MirOperand::Constant(_) => false,
        }
    }

    /// Whether `value` aliases a proven literal-indexed get-result carrier.
    fn is_literal_get_alias_value(&self, value: &MirValue) -> bool {
        let Some(scope) = self.machine.active_scope() else {
            return false;
        };
        let MirValueKind::Operand(operand) = &value.kind else {
            return false;
        };
        MirSlot::from_operand(operand).is_some_and(|slot| {
            scope
                .exemptions
                .literal_indexed_access
                .as_ref()
                .is_some_and(|plan| plan.is_get_slot(slot))
        })
    }
}

impl MirVisitor for DeviceSafeClassifier<'_> {
    /// Select bodies by role, enter an atomic per-function scope before visiting declarations and
    /// statements, and always exit back to `Idle` so no cache or allowance can leak across bodies.
    /// Unselected host bodies are skipped completely.
    fn visit_function(&mut self, function: &MirFunction) {
        if self.device.role_for_function(function).is_none() {
            if self.machine.try_enter_host_function().is_err() {
                return;
            }
            return;
        }
        let scope = self.build_function_scope(function);
        if self.machine.try_enter_device_function(scope).is_err() {
            return;
        }
        self.check_function_header_and_channels(function);
        crate::visit::walk_function(self, function);
        if self.machine.try_exit_device_function().is_err() {
            // Balanced enter succeeded; kept panic-free under crate hygiene budgets.
        }
    }

    /// Apply struct/record-parameter memory rules only in lane form; other parameters use
    /// value-type rules.
    fn visit_param(&mut self, param: &MirParam) {
        if self.machine.active_scope().is_none() {
            return;
        }
        if self.machine.allows_lane_form()
            && (crate::class_param::struct_def_of_type(param.ty, self.validation).is_some()
                || matches!(self.types().get(param.ty.semantic_id()), Type::Record(_)))
        {
            self.check_genus_param(param);
        } else {
            self.check_device_type(param.ty);
        }
    }

    /// Check runtime locals, excluding cached struct parameters and recognized non-runtime
    /// carriers. Producer statements are still checked separately; skipping a declaration is not
    /// dead-code removal.
    fn visit_local(&mut self, local: &MirLocal) {
        if self.machine.is_local_declaration_skipped(local.id, |plan| {
            plan.is_index_slot(&MirPlace::local(local.id))
                || plan.is_get_slot(MirSlot::Local(local.id))
        }) {
            return;
        }
        self.check_device_type(local.ty);
    }

    /// Apply the same declaration exceptions to function-local temporary IDs.
    fn visit_temp(&mut self, temp: &MirTemp) {
        if self.machine.is_temp_declaration_skipped(temp.id, |plan| {
            plan.is_index_slot(&MirPlace::temp(temp.id)) || plan.is_get_slot(MirSlot::Temp(temp.id))
        }) {
            return;
        }
        self.check_device_type(temp.ty);
    }

    /// Check writes first, then dispatch supported runtime families or restrict artifact traversal.
    /// Ordinary calls and unsupported runtime calls record a gap without walking children; admitted
    /// runtime calls normally walk destinations and operands. This is not an exhaustive error
    /// listing.
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        if self.machine.active_scope().is_none() {
            return;
        }
        self.check_genus_write(stmt);
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                classify_assign_statement(self, stmt, place, value);
            }
            MirStatementKind::Call { .. } => self.machine.record_policy(SHAPE_DEVICE_FUNCTION_CALL),
            MirStatementKind::RuntimeCall { destination, call } => {
                classify_runtime_call_statement(self, stmt, destination.as_ref(), call);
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
        let edge_kind = match &terminator.kind {
            MirTerminatorKind::Return(_) => TerminatorEdgeKind::Return,
            MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Branch { .. }
            | MirTerminatorKind::Unreachable => TerminatorEdgeKind::StructuredEdge,
            MirTerminatorKind::TryCall { .. } => TerminatorEdgeKind::TryCall,
            MirTerminatorKind::ReturnError(_) => TerminatorEdgeKind::ReturnError,
            MirTerminatorKind::Switch { .. } => TerminatorEdgeKind::Switch,
        };
        match self.machine.classify_terminator_edge(edge_kind) {
            TerminatorEdgeDecision::Walk => crate::visit::walk_terminator(self, terminator),
            TerminatorEdgeDecision::Skip => {}
            TerminatorEdgeDecision::RecordAbi(shape) => self.machine.record_abi(shape),
            TerminatorEdgeDecision::RecordPolicyAndWalk => {
                self.machine
                    .record_policy(format!("device {} terminator", terminator.kind.kind_name()));
                crate::visit::walk_terminator(self, terminator);
            }
        }
    }

    /// Check computed value types except recognized output tuples, literal-get aliases, and tensor
    /// unaries with a recipe path. Still check narrow arithmetic and walk all child operands.
    fn visit_value(&mut self, value: &MirValue) {
        if self.machine.active_scope().is_none() {
            return;
        }
        // Only operand copies from known output-set carriers bypass the tuple value check;
        // returning tuples elsewhere must not grant every computation the same exception.
        let is_result_aggregation = self.is_result_aggregation_value(value);
        let is_literal_get_alias = self.is_literal_get_alias_value(value);
        // The shared unary set is constrained to tensor results. Scalar unaries still need
        // their ordinary type admission; this exception is not a general math-function
        // capability flag.
        let admitted_tensor_unary = is_admitted_tensor_unary_value(self.types(), value);
        if !is_result_aggregation && !is_literal_get_alias && !admitted_tensor_unary {
            self.check_device_type(value.ty);
        }
        self.check_narrow_arithmetic(value);
        crate::visit::walk_value(self, value);
    }

    /// Check projection shape and then visit index operands; no storage or type facts are mutated.
    fn visit_place(&mut self, place: &MirPlace) {
        if self.machine.active_scope().is_none() {
            return;
        }
        self.check_place(place);
        crate::visit::walk_place(self, place);
    }

    /// Bypass the container type of tuple constructs, which can represent flattened output sets.
    /// Slot and assigned-value checks separately restrict tuple carriers to recognized output sets.
    /// Other aggregates keep their own type check as well as the field operand walk.
    fn visit_aggregate(&mut self, aggregate: &MirAggregate) {
        if self.machine.active_scope().is_none() {
            return;
        }
        if !matches!(aggregate.kind, MirAggregateKind::Tuple) {
            self.check_device_type(aggregate.ty);
        }
        crate::visit::walk_aggregate(self, aggregate);
    }
}

/// Dispatch a runtime-call statement against the shared device intrinsic admission rules.
fn classify_runtime_call_statement(
    classifier: &mut DeviceSafeClassifier<'_>,
    stmt: &MirStatement,
    destination: Option<&MirPlace>,
    call: &MirRuntimeCall,
) {
    let has_literal_plan = classifier
        .machine
        .active_scope()
        .is_some_and(|scope| scope.exemptions.literal_indexed_access.is_some());
    if matches!(
        call.intrinsic,
        MirIntrinsic::GpuBuiltin(_) | MirIntrinsic::Collection(MirCollectionOp::Length)
    ) {
        crate::visit::walk_stmt(classifier, stmt);
        return;
    }
    if matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorShift)
    ) && classifier.machine.active_scope().is_some_and(|scope| {
        scope
            .exemptions
            .shift_views
            .is_shifted_destination(destination)
    }) {
        if let Some(dest) = destination {
            classifier.visit_place(dest);
        }
        if let Some(receiver) = call.args.first() {
            classifier.visit_operand(receiver);
        }
        return;
    }
    if matches!(call.intrinsic, MirIntrinsic::TensorEdgePolicy(_))
        && classifier.machine.active_scope().is_some_and(|scope| {
            scope
                .exemptions
                .shift_views
                .is_view_destination(destination)
        })
    {
        crate::visit::walk_stmt(classifier, stmt);
        return;
    }
    if has_literal_plan
        && matches!(
            call.intrinsic,
            MirIntrinsic::Collection(MirCollectionOp::TensorGet | MirCollectionOp::TensorSet)
        )
    {
        classify_literal_indexed_access(classifier, destination, &call.args);
        return;
    }
    if let MirIntrinsic::Atomic(op) = &call.intrinsic {
        classifier
            .machine
            .record_policy(format!("kernel atomic runtime call {}", op.spelling()));
        return;
    }
    if matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorSlice)
    ) {
        classifier
            .machine
            .record_policy(SHAPE_KERNEL_TENSOR_VIEW_OP);
        return;
    }
    if let Some(((local, field), _)) = crate::device_copy_into::projected_copy_operands(call)
        && destination.is_none()
        && classifier
            .machine
            .active_scope()
            .and_then(|scope| scope.pointwise_class_copy)
            == Some((local, field))
    {
        if classifier
            .class_param_use_for_local(local)
            .is_some_and(|usage| {
                usage
                    .tensor_field(field)
                    .is_some_and(|tensor| tensor.writable)
            })
        {
            crate::visit::walk_stmt(classifier, stmt);
        } else {
            classifier.machine.record_policy(SHAPE_GENUS_PARAM_WRITE);
        }
        return;
    }
    // These tensor operations and reduction/scan forms have shared recipe-planning paths.
    // Admission here checks their children, not whether every target implements the recipe.
    // The target's planner/emitter must still refuse unsupported operations or shapes.
    if is_admitted_recipe_intrinsic(&call.intrinsic) {
        crate::visit::walk_stmt(classifier, stmt);
        return;
    }
    // Scalar casts, d64 store conversions, d64-to-integer conversions, scalar extrema, and
    // scalar ldexp require structured lane control flow; the target still checks the
    // conversion pair and fault behavior.
    if classifier.machine.allows_lane_scalars() && is_admitted_lane_scalar_call(classifier, call) {
        crate::visit::walk_stmt(classifier, stmt);
        return;
    }
    // Keep rejected collection names visible so the caller can identify the unsupported op.
    reject_runtime_call(classifier, call);
}

/// Whether `intrinsic` belongs to the closed set of tensor-recipe, reduction/scan, or pointwise
/// tensor-lift intrinsics admitted for child traversal.
fn is_admitted_recipe_intrinsic(intrinsic: &MirIntrinsic) -> bool {
    matches!(
        intrinsic,
        MirIntrinsic::Collection(
            MirCollectionOp::SinCos
                | MirCollectionOp::Sum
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
                | MirCollectionOp::TensorLogSumExp
                | MirCollectionOp::TensorLogSumExpVjp
                | MirCollectionOp::TensorSoftmax
                | MirCollectionOp::TensorLayerNorm
                | MirCollectionOp::TensorRmsNorm
                | MirCollectionOp::TensorRope
                | MirCollectionOp::TensorRopeHalf
                | MirCollectionOp::TensorGather
                | MirCollectionOp::TensorIndexedGather
                | MirCollectionOp::TensorIndexedScatter
                | MirCollectionOp::TensorScatterAdd
                | MirCollectionOp::TensorTopk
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
                    MirMathFunction::Sqrt
                        | MirMathFunction::Rsqrt
                        | MirMathFunction::Exp
                        | MirMathFunction::Sin
                        | MirMathFunction::Cos
                        | MirMathFunction::Sign
                        | MirMathFunction::Floor
                        | MirMathFunction::Ceiling
                        | MirMathFunction::Round
                        | MirMathFunction::Truncate,
                )
                | MirCollectionOp::TensorLdexp
                | MirCollectionOp::TensorFma,
        ) | MirIntrinsic::RoutedContraction(_)
            | MirIntrinsic::TensorPermute(_)
            | MirIntrinsic::ThreadReduce(_)
            | MirIntrinsic::Scan(_)
            | MirIntrinsic::ShapedCompare(_)
            // Pointwise lifts share the tensor-expression path. Operators outside this closed
            // set keep the runtime-call refusal instead of being approximated.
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
            )
    )
}

/// Whether `call` is one of the lane-scalar conversions or scalar intrinsics admitted in lane and
/// single-lane forms.
fn is_admitted_lane_scalar_call(
    classifier: &DeviceSafeClassifier<'_>,
    call: &MirRuntimeCall,
) -> bool {
    classifier.is_plain_scalar_conversion(call)
        || classifier.is_d64_store_conversion(call)
        || classifier.is_d64_int_conversion(call)
        || classifier.is_f32_i64_conversion(call)
        || classifier.is_scalar_extremum(call)
        || matches!(
            call.intrinsic,
            MirIntrinsic::Collection(MirCollectionOp::Ldexp | MirCollectionOp::Fma)
        )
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
    let Some(scope) = classifier.machine.active_scope() else {
        return;
    };
    let is_dead_fold = is_fold_artifact_type(classifier.types(), value.ty)
        && scope.exemptions.dead_fold_artifacts.contains(&place.base);
    let is_throw = place.projections.is_empty() && scope.exemptions.is_throw_slot(&place.base);
    let is_shift_offset = scope.exemptions.shift_views.is_offset_storage_place(place);
    // Fold artifacts include the temp-to-local copies left after shape folding. Avoid classifying
    // an unread artifact as a runtime aggregate, while retaining the destination projection check.
    // The MIR producer remains in place: only its classification traversal changes. Target planning
    // still has to recognize the artifact in the unchanged body.
    if is_dead_fold
        || is_throw
        || is_shift_offset
        || classifier.is_dead_non_kernel_scalar_const_copy(place, value)
    {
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
    let Some(scope) = classifier.machine.active_scope() else {
        return;
    };
    // Compile-time coordinate carriers are already proven by the literal-access plan and need not
    // be representable as device arrays. Do not apply that exception without a complete plan.
    let literal_index = scope
        .exemptions
        .literal_indexed_access
        .as_ref()
        .is_some_and(|plan| plan.is_index_slot(destination));
    if literal_index
        || scope
            .exemptions
            .shift_views
            .is_offset_storage_place(destination)
    {
        classifier.visit_place(destination);
        return;
    }
    let dead_fold_artifact = scope
        .exemptions
        .dead_fold_artifacts
        .contains(&destination.base)
        && matches!(
            aggregate.kind,
            MirAggregateKind::Array | MirAggregateKind::Tensor
        );
    // Lane-local structs are field-wise values; visit_aggregate still checks their declared fields.
    let lane_form_struct = matches!(aggregate.kind, MirAggregateKind::Struct(_))
        && scope.execution_form.allows_lane_form();
    if !dead_fold_artifact
        && !lane_form_struct
        && !matches!(
            aggregate.kind,
            MirAggregateKind::Vector | MirAggregateKind::Matrix | MirAggregateKind::Tuple
        )
    {
        classifier
            .machine
            .record_policy(SHAPE_KERNEL_AGGREGATE_CONSTRUCT);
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
    classifier.machine.record_policy(shape);
}

/// Extract the destination place written by `stmt`, if any.
fn statement_destination(stmt: &MirStatement) -> Option<&MirPlace> {
    match &stmt.kind {
        MirStatementKind::Assign { place, .. } => Some(place),
        MirStatementKind::Call { destination, .. }
        | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
        MirStatementKind::Construct { destination, .. } => Some(destination),
    }
}

/// Check whether a write into a flattened class parameter's projections is admitted.
fn class_param_write_policy_gap(
    use_info: &ClassParamUse,
    projections: &[MirProjection],
) -> Option<&'static str> {
    let Some(MirProjection::Field(field)) = projections.first() else {
        return Some(SHAPE_GENUS_PARAM_WRITE);
    };
    let Some(tensor_field) = use_info.tensor_field(*field) else {
        return Some(SHAPE_GENUS_PARAM_WRITE);
    };
    let indexed_element = matches!(
        projections.get(1),
        Some(MirProjection::Index(_) | MirProjection::ProvenIndex(_))
    );
    if !indexed_element || !tensor_field.declared_mutable {
        return Some(SHAPE_GENUS_PARAM_WRITE);
    }
    if use_info.param_mode != crate::MirParamMode::MutRef {
        return Some(SHAPE_GENUS_PARAM_MUTABLE);
    }
    None
}

/// Resolve the leaf element when a field chain lands on a `Vector` field at `depth`.
fn vector_field_chain_leaf(
    vector: crate::MirDeviceVectorLayout,
    projections: &[MirProjection],
    depth: usize,
) -> Option<MirDeviceViewElement> {
    if depth + 1 == projections.len() {
        return Some(MirDeviceViewElement::Vector(vector));
    }
    if depth + 2 == projections.len()
        && matches!(
            projections[depth + 1],
            MirProjection::VectorLane(_) | MirProjection::Index(_) | MirProjection::ProvenIndex(_)
        )
    {
        return Some(MirDeviceViewElement::Scalar(vector.element));
    }
    None
}

/// Return the first named field symbol in a projection sequence, if any.
fn first_field_projection(projections: &[MirProjection]) -> Option<radix_lexer::Symbol> {
    projections.iter().find_map(|projection| {
        if let MirProjection::Field(name) = projection {
            Some(*name)
        } else {
            None
        }
    })
}

/// Whether the projections following a class tensor field (`param.tensor_field...`) are admitted.
fn is_valid_tensor_field_projections(projections: &[MirProjection]) -> bool {
    let Some((first, rest)) = projections.split_first() else {
        return true;
    };
    matches!(
        first,
        MirProjection::Index(_) | MirProjection::ProvenIndex(_)
    ) && rest.iter().all(|projection| {
        matches!(
            projection,
            MirProjection::Index(_)
                | MirProjection::ProvenIndex(_)
                | MirProjection::VectorLane(_)
                | MirProjection::Field(_)
        )
    })
}

/// Check projections rooted at a record-element device view (`view[i].field` or
/// `view[i].field[j|lane]`). Whole-record loads are not admitted on this path.
fn record_view_place_gap(
    layout: &MirStructLayout,
    projections: &[MirProjection],
) -> Option<&'static str> {
    if !matches!(projections.len(), 2 | 3) {
        return Some(SHAPE_DEVICE_PLACE_PROJECTION);
    }
    if !matches!(
        projections.first(),
        Some(MirProjection::Index(_) | MirProjection::ProvenIndex(_))
    ) {
        return Some(SHAPE_DEVICE_PLACE_PROJECTION);
    }
    let Some(MirProjection::Field(name)) = projections.get(1) else {
        return Some(SHAPE_DEVICE_PLACE_PROJECTION);
    };
    if let Some(third) = projections.get(2)
        && !matches!(
            third,
            MirProjection::Index(_) | MirProjection::ProvenIndex(_) | MirProjection::VectorLane(_)
        )
    {
        return Some(SHAPE_DEVICE_PLACE_PROJECTION);
    }
    if layout.fields.iter().any(|field| field.name == *name) {
        None
    } else {
        Some(SHAPE_DEVICE_PLACE_PROJECTION)
    }
}

/// Whether `projections` matches the lane-form scalarized local-field projection allowance.
fn is_scalarized_local_field_projection(projections: &[MirProjection]) -> bool {
    matches!(
        projections,
        [MirProjection::Field(_)] | [MirProjection::Field(_), MirProjection::VectorLane(_)]
    )
}

/// Whether `projection` belongs to the generic device projection set outside parameter/local
/// allowances.
fn is_generic_device_projection(projection: &MirProjection) -> bool {
    matches!(
        projection,
        MirProjection::Index(_)
            | MirProjection::ProvenIndex(_)
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
    )
}

/// Whether `scalar` is admitted as a dense rank-one device-view scalar element.
fn is_device_view_scalar_element(scalar: MirScalarLayout) -> bool {
    matches!(
        scalar,
        MirScalarLayout::F16
            | MirScalarLayout::Bf16
            | MirScalarLayout::F32
            | MirScalarLayout::F64
            | MirScalarLayout::I8
            | MirScalarLayout::I16
            | MirScalarLayout::U16
            | MirScalarLayout::I32
            | MirScalarLayout::U32
            | MirScalarLayout::I64
            | MirScalarLayout::U64
            | MirScalarLayout::D64
            | MirScalarLayout::U8
    )
}

/// Packed device-view vectors admit widths two, three and four; the layout resolver
/// separately restricts width three to four-byte lanes.
fn is_device_view_vector(vector: crate::MirDeviceVectorLayout) -> bool {
    matches!(vector.width, 2..=4) && (vector.width != 3 || vector.element.size_bits() == 32)
}

/// Whether a device-view element is a narrow scalar carrier.
fn is_narrow_view_element(element: MirDeviceViewElement) -> bool {
    matches!(
        element,
        MirDeviceViewElement::Scalar(
            MirScalarLayout::F16
                | MirScalarLayout::I8
                | MirScalarLayout::U8
                | MirScalarLayout::I16
                | MirScalarLayout::U16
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
#[cfg(test)]
#[path = "safe_test.rs"]
mod safe_test;
