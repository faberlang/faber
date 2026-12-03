//! Pre-execution structural capability classification for the MIR interpreter.
//!
//! Borrows a `ValidatedMir` program and its matching validation context, and returns
//! deduplicated `CapabilityGap` values through `Lowerability` without consuming the proof token.
//! Validation belongs to `radix-mir`; this module inventories capability gaps separately from
//! interpreter execution (`lib.rs`) and runtime intrinsic dispatch (`runtime.rs`). It does not
//! interpret operands, consult a host, or emit diagnostics. Its only effects are allocations for
//! the walk and verdict.
//!
//! Every function and block is inspected, including unreachable code. Some shapes are classified
//! conservatively even though the evaluator has dispatch for them. Gaps retain first-encounter
//! order and are deduplicated by shape text, not source location. The explicit-entry check runs
//! only when the validation context contains an interner; an absent interner is not itself a gap.
//!
//! `Capable` means that this walk found no listed structural refusal, not that execution will
//! succeed. Intrinsic-family support does not prove support for every payload, conversion target,
//! host provider, or kernel policy. Dynamic checks, resource limits, and effects remain the
//! responsibility of `run_entry`, the runtime evaluator, and `Host`. Execution entry points do not
//! require this verdict: callers can use it as an independent inventory rather than an execution
//! permission token.

use handroll::FxHashSet;
use radix_mir::names::MirNames;
use radix_mir::{
    CapabilityGap, Lowerability, MirAggregateFields, MirAggregateItem, MirCallee,
    MirHostLaneCaptureMode, MirIntrinsic, MirOperand, MirOptionChainLink, MirOptionOp, MirPlace,
    MirProjection, MirProviderKind, MirRuntimeAbi, MirRuntimeAbiFamily, MirRuntimeCall,
    MirStatementKind, MirTerminatorKind, MirValueKind, ValidatedMir,
};
use radix_types::{Type, TypeId, TypeTable};

/// Stable category slug for a missing interpreter shape, independent of its descriptive text.
pub(crate) const SLUG_UNSUPPORTED: &str = "unsupported-mir-shape";
/// Stable category slug for a shape refused by the runner's target policy.
pub(crate) const SLUG_POLICY: &str = "target-policy-rejection";

/// A valid MIR shape the interpreter has not implemented yet.
fn not_yet_shape(shape: impl Into<String>) -> CapabilityGap {
    CapabilityGap::UnsupportedMirShape {
        shape: shape.into(),
        slug: SLUG_UNSUPPORTED,
    }
}

/// Family-level description of how the interpreter handles a runtime ABI operation.
///
/// This is an inventory, not a per-call execution guarantee. Payload restrictions and host
/// availability are checked separately. `runner_dispatch_status` assigns each family one status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunnerDispatchStatus {
    /// The runner handles the family, but individual operations may still fail or use `Host`.
    ///
    /// This includes diagnostics and input; it does not mean execution is free of host effects.
    Implement,
    /// Provider dispatch crosses the generic `Host` boundary, which may refuse the request.
    ///
    /// This family-level status does not override the classifier's package-provider refusal.
    HostDelegate,
    /// The family is deliberately unavailable as an operation in host script execution.
    IntentionalReject,
    /// No runner dispatch is provided yet. No family currently maps to this status.
    Defer,
}

/// Return the runner's family-level dispatch classification without inspecting a program or host.
///
/// The exhaustive match forces new ABI families to receive an explicit classification. This
/// function neither executes an intrinsic nor checks its parameters; `HostDelegate` in particular
/// does not promise that a concrete host can service it. It has no failure or diagnostic channel.
#[must_use]
pub fn runner_dispatch_status(family: MirRuntimeAbiFamily) -> RunnerDispatchStatus {
    match family {
        MirRuntimeAbiFamily::RuntimeDiagnostic
        | MirRuntimeAbiFamily::RuntimeAssert
        | MirRuntimeAbiFamily::RuntimeFormat
        | MirRuntimeAbiFamily::RuntimeConvert
        | MirRuntimeAbiFamily::RuntimeCollection
        | MirRuntimeAbiFamily::RuntimePanic
        | MirRuntimeAbiFamily::RuntimeReadLine
        | MirRuntimeAbiFamily::RuntimeSuspend
        | MirRuntimeAbiFamily::RuntimeEligibilityScope
        | MirRuntimeAbiFamily::RuntimeDeviceBlock
        | MirRuntimeAbiFamily::RuntimeCursorStream
        | MirRuntimeAbiFamily::RuntimeChannel
        | MirRuntimeAbiFamily::RuntimeGradient
        | MirRuntimeAbiFamily::RuntimeTypeCheck
        | MirRuntimeAbiFamily::RuntimeTensorShapeCheck
        | MirRuntimeAbiFamily::RuntimeTensorShapeSize
        | MirRuntimeAbiFamily::RuntimeTensorEdgePolicy
        | MirRuntimeAbiFamily::RuntimeDuplicate
        | MirRuntimeAbiFamily::RuntimeTensorLift
        | MirRuntimeAbiFamily::RuntimePow
        | MirRuntimeAbiFamily::RuntimeScan
        | MirRuntimeAbiFamily::RuntimeHostLaneLaunch => RunnerDispatchStatus::Implement,
        MirRuntimeAbiFamily::RuntimeProvider => RunnerDispatchStatus::HostDelegate,
        // Device-only operations, unexpanded vector operations, and staged
        // internal carriers are not host-script work.
        MirRuntimeAbiFamily::RuntimeThreadReduce
        | MirRuntimeAbiFamily::RuntimeVectorOp
        | MirRuntimeAbiFamily::RuntimeShapedCompare
        | MirRuntimeAbiFamily::RuntimeTensorPermute
        | MirRuntimeAbiFamily::RuntimeAtomic
        | MirRuntimeAbiFamily::RuntimeGpuBuiltin => RunnerDispatchStatus::IntentionalReject,
    }
}

/// Treat host delegation as structurally dispatchable without probing host availability.
fn family_dispatchable_in_script(family: MirRuntimeAbiFamily) -> bool {
    matches!(
        runner_dispatch_status(family),
        RunnerDispatchStatus::Implement | RunnerDispatchStatus::HostDelegate
    )
}

/// Inventory known structural refusals in a validated program without executing it.
///
/// The token supplies the program and coherent type/interner context. All functions and blocks
/// are scanned, not only those reachable from the entry. If an interner is present, absence of
/// an explicit entry contributes a gap; without an interner, that check is skipped. Entry identity
/// uses `MirNames::explicit_entry_function`, the same query used by the entry execution wrappers,
/// rather than a fallback to an arbitrary function. An empty program with no interner can
/// therefore be classified capable even though it cannot be run as an entry program.
///
/// The walk inspects statement/terminator operands and selected projections, not every fact in
/// the context. Intrinsics are checked by ABI family with a package-provider exception; conversion
/// payload types/defaults and device bodies are not recursively classified here. Callee identities
/// are not resolved, and only closure-capture projections are checked on write destinations.
///
/// Returns [`Lowerability::Capable`] when no listed gap is found, or
/// [`Lowerability::Rejected`] with nonempty, shape-deduplicated gaps in discovery order. Neither
/// verdict emits diagnostics or calls `Host`. The classifier rejects call links and capture writes
/// even where the evaluator implements them, so rejection is not proof that execution would fail.
/// A capable verdict is not a validation of dynamic values, a host-capability probe, or a guarantee
/// that `run_entry` can start or finish execution.
#[must_use]
pub fn classify_runner_lowerability(validated: &ValidatedMir<'_>) -> Lowerability {
    let program = validated.program();
    let validation = validated.validation();
    let mut gaps: Vec<CapabilityGap> = Vec::new();
    let mut seen: FxHashSet<String> = FxHashSet::default();

    // Entry discovery needs the matching interner; do not infer entry identity from vector
    // position or function id. Without that context the walk still inventories other gaps.
    if let Some(interner) = validation.interner.as_interner() {
        let names = MirNames::new(program, validation.types.as_table(), interner);
        if names.explicit_entry_function().is_none() {
            push_gap(
                &mut gaps,
                &mut seen,
                CapabilityGap::UnsupportedMirShape {
                    shape: radix_mir::names::NO_ENTRY_FUNCTION.to_owned(),
                    slug: SLUG_UNSUPPORTED,
                },
            );
        }
    }

    let types = validation.types.as_table();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                classify_statement(&statement.kind, types, &mut gaps, &mut seen);
            }
            classify_terminator(&block.terminator.kind, &mut gaps, &mut seen);
        }
    }

    if gaps.is_empty() {
        Lowerability::Capable
    } else {
        Lowerability::Rejected(gaps)
    }
}

/// Inspect computed inputs and writable destinations without simulating assignment or calls.
fn classify_statement(
    kind: &MirStatementKind,
    types: &TypeTable,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    match kind {
        MirStatementKind::Assign { place, value } => {
            classify_value(&value.kind, gaps, seen);
            classify_place_write(place, gaps, seen);
        }
        // Error-conversion arms are ordinary calls in their error blocks, so the same call walk
        // covers them even when the success path would never enter those blocks.
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            classify_callee(callee, gaps, seen);
            classify_operands(args, gaps, seen);
            if let Some(place) = destination {
                classify_place_write(place, gaps, seen);
            }
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            classify_runtime_call(call, types, gaps, seen);
            classify_operands(&call.args, gaps, seen);
            if let Some(place) = destination {
                classify_place_write(place, gaps, seen);
            }
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            classify_aggregate_fields(&aggregate.fields, gaps, seen);
            classify_place_write(destination, gaps, seen);
        }
    }
}

/// Classify only intrinsic-family policy, not target types, defaults, or nested payload bodies.
///
/// The statement walker handles explicit arguments and destinations. Dense and sparse tensor
/// conversions both use `Value::Tensor`, so carrier identity alone is not a structural refusal;
/// dynamic conversion checks still belong to `conversio.rs`.
fn classify_runtime_call(
    call: &MirRuntimeCall,
    types: &TypeTable,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    // A projected reference capture cannot keep its address fixed for the whole
    // launch; keep this refusal aligned with the runner's unsupported text.
    if let MirIntrinsic::HostLaneLaunch(launch) = &call.intrinsic {
        let projected_reference = launch.captures.iter().zip(call.args.iter().skip(1)).any(
            |(capture, operand)| {
                matches!(
                    capture,
                    MirHostLaneCaptureMode::Ref | MirHostLaneCaptureMode::MutRef
                ) && matches!(operand, MirOperand::Place(place) if !place.projections.is_empty())
            },
        );
        if projected_reference {
            push_gap(
                gaps,
                seen,
                not_yet_shape("projected host lane reference capture"),
            );
            return;
        }
    }
    classify_intrinsic(&call.intrinsic, types, gaps, seen);
}

/// Inspect branch inputs and both call destinations, and record refused terminal shapes.
///
/// Even an unreachable terminator in a block that execution would skip contributes a gap.
fn classify_terminator(
    kind: &MirTerminatorKind,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    match kind {
        MirTerminatorKind::Return(operand) => {
            if let Some(operand) = operand {
                classify_operand(operand, gaps, seen);
            }
        }
        MirTerminatorKind::ReturnError(operand) => classify_operand(operand, gaps, seen),
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            classify_callee(callee, gaps, seen);
            classify_operands(args, gaps, seen);
            if let Some(destination) = destination {
                classify_place_write(destination, gaps, seen);
            }
            classify_place_write(error_place, gaps, seen);
        }
        MirTerminatorKind::Goto(_) => {}
        MirTerminatorKind::Branch { condition, .. } => classify_operand(condition, gaps, seen),
        MirTerminatorKind::Switch { value, .. } => classify_operand(value, gaps, seen),
        MirTerminatorKind::ReturnThread => {
            push_gap(gaps, seen, not_yet_shape("return_thread terminator"))
        }
        MirTerminatorKind::Unreachable => {
            push_gap(gaps, seen, not_yet_shape("unreachable terminator"))
        }
    }
}

/// Refuse package providers before applying the coarser runtime-family classification.
///
/// Device atomics, GPU builtins, and thread reductions receive policy gaps. Other nondispatchable
/// families receive unsupported-shape gaps; this distinction is separate from the status enum.
fn classify_intrinsic(
    intrinsic: &MirIntrinsic,
    types: &TypeTable,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    if let MirIntrinsic::Convert(conversion) = intrinsic
        && is_ranged_float_type(types, conversion.target_ty.semantic_id())
    {
        push_gap(gaps, seen, not_yet_shape("ranged float policy"));
        return;
    }
    if let MirIntrinsic::Provider(provider) = intrinsic
        && provider.kind == MirProviderKind::Package
    {
        push_gap(
            gaps,
            seen,
            not_yet_shape("package provider has no runner host bridge"),
        );
        return;
    }
    let family = MirRuntimeAbi::from_intrinsic(intrinsic).family;
    if family_dispatchable_in_script(family) {
        return;
    }
    let shape = match family {
        // Keep these shape labels aligned with runtime refusal text so consumers can group
        // preflight and execution failures without depending on their source locations.
        MirRuntimeAbiFamily::RuntimeSuspend => "intrinsic Cede",
        MirRuntimeAbiFamily::RuntimeCursorStream => "intrinsic CursorStream",
        MirRuntimeAbiFamily::RuntimeChannel => "intrinsic Sermo",
        MirRuntimeAbiFamily::RuntimeAtomic => "intrinsic Atomic",
        MirRuntimeAbiFamily::RuntimeGpuBuiltin => "intrinsic GpuBuiltin",
        MirRuntimeAbiFamily::RuntimeThreadReduce => "intrinsic FilumReduce",
        _ => "intrinsic",
    };
    let gap = if matches!(
        family,
        MirRuntimeAbiFamily::RuntimeAtomic
            | MirRuntimeAbiFamily::RuntimeGpuBuiltin
            | MirRuntimeAbiFamily::RuntimeThreadReduce
    ) {
        // These operations require device execution rather than a host-script implementation.
        CapabilityGap::TargetPolicyRejection {
            shape: shape.to_owned(),
            slug: SLUG_POLICY,
        }
    } else {
        not_yet_shape(shape)
    };
    push_gap(gaps, seen, gap);
}

/// Descend into value operands; arithmetic and value-dependent traps are execution concerns.
#[allow(clippy::match_same_arms)]
fn classify_value(
    kind: &MirValueKind,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    match kind {
        MirValueKind::Operand(operand) => classify_operand(operand, gaps, seen),
        MirValueKind::Unary { operand, .. } => classify_operand(operand, gaps, seen),
        MirValueKind::TensorExtent { tensor, .. } => classify_operand(tensor, gaps, seen),
        MirValueKind::Binary { lhs, rhs, .. } => {
            classify_operand(lhs, gaps, seen);
            classify_operand(rhs, gaps, seen);
        }
        MirValueKind::Option(op) => classify_option_op(op, gaps, seen),
        MirValueKind::Closure(closure) => classify_operand(&closure.environment, gaps, seen),
    }
}

/// Inspect every option operand regardless of runtime nil/non-nil contents.
fn classify_option_op(
    op: &MirOptionOp,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    match op {
        MirOptionOp::None => {}
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => classify_operand(operand, gaps, seen),
        MirOptionOp::Coalesce { value, fallback } => {
            classify_operand(value, gaps, seen);
            classify_operand(fallback, gaps, seen);
        }
        MirOptionOp::Chain { base, link } => {
            classify_operand(base, gaps, seen);
            classify_option_chain_link(link, gaps, seen);
        }
    }
}

/// Inspect chain inputs and record a gap for every call link, without testing its callee.
/// This is conservative: the option evaluator in `runtime.rs` also has call-link dispatch.
fn classify_option_chain_link(
    link: &MirOptionChainLink,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
        MirOptionChainLink::Index(index) => classify_operand(index, gaps, seen),
        MirOptionChainLink::Call { callee, args } => {
            classify_callee(callee, gaps, seen);
            classify_operands(args, gaps, seen);
            push_gap(gaps, seen, not_yet_shape("option chain call"));
        }
    }
}

/// Inspect computed callee operands without resolving function identities or host symbols.
fn classify_callee(
    callee: &MirCallee,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    match callee {
        MirCallee::Function(_) | MirCallee::Definition { .. } | MirCallee::Closure(_) => {}
        MirCallee::Value(operand) => classify_operand(operand, gaps, seen),
    }
}

/// Preserve operand order when collecting nested gaps into the shared verdict.
fn classify_operands(
    operands: &[MirOperand],
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    for operand in operands {
        classify_operand(operand, gaps, seen);
    }
}

/// Only place operands carry projections to inspect; constants and ids need no lookup here.
fn classify_operand(
    operand: &MirOperand,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    if let MirOperand::Place(place) = operand {
        classify_place_read(place, gaps, seen);
    }
}

/// Inspect ordered, spread, named, and keyed inputs without constructing an aggregate.
fn classify_aggregate_fields(
    fields: &MirAggregateFields,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    match fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        classify_operand(operand, gaps, seen);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                classify_operand(&item.value, gaps, seen);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                classify_operand(&item.key, gaps, seen);
                classify_operand(&item.value, gaps, seen);
            }
        }
    }
}

/// Recurse into index operands on reads; no read-projection variant is directly refused here.
fn classify_place_read(
    place: &MirPlace,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    for projection in &place.projections {
        if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection {
            classify_operand(index, gaps, seen);
        }
    }
}

/// Record closure-capture writes even though `project_write` handles matched captures.
///
/// Other write projections, including their index operands, are not inspected by this helper.
fn classify_place_write(
    place: &MirPlace,
    gaps: &mut Vec<CapabilityGap>,
    seen: &mut FxHashSet<String>,
) {
    for projection in &place.projections {
        let shape = match projection {
            MirProjection::ClosureCapture { .. } => "closure capture projection write",
            _ => continue,
        };
        push_gap(gaps, seen, not_yet_shape(shape));
    }
}

/// Whether a semantic type resolves through aliases and access markers to a ranged float policy.
fn is_ranged_float_type(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::RangedFloat { .. } => return true,
            _ => return false,
        }
    }
}

/// Keep the first gap for each shape text, even if later gaps carry another category slug.
fn push_gap(gaps: &mut Vec<CapabilityGap>, seen: &mut FxHashSet<String>, gap: CapabilityGap) {
    // A repeated refusal should not drown out distinct unsupported constructs.
    if seen.insert(gap.shape().to_owned()) {
        gaps.push(gap);
    }
}
