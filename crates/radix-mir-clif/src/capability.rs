//! Structural CLIF capability checks before Cranelift emission.
//!
//! The normal inputs are validated MIR and the token's type/signature tables. Validation
//! owns MIR well-formedness; this module only asks whether known shapes have native support.
//! The fixture entry accepts a bare program plus its matching type table and cannot check
//! optional-parameter facts that require callable signatures. Type IDs must belong to that
//! table, and alias/reference chains traversed here must terminate.
//!
//! The visitor records gaps in traversal order without deduplication; nested type helpers
//! generally return the first gap they find rather than enumerating every unsupported child.
//! Whole-program and entry-reachable checks are separate APIs. Reachability follows selected
//! static edges, not arbitrary function-value flow, and does not prune unreachable blocks.
//! `Lowerability::Capable` means this walk found no gap, not that emission, linking or
//! execution is guaranteed to succeed. The private lowering remains the fail-closed boundary
//! for missing representations and metadata not caught here.
//!
//! The classifier reads semantic type identities, not physical layout IDs or nominal-field
//! and closure-environment side tables. Those remain inputs to the lowering. Runtime-call
//! allowlists are family-level checks, not complete argument/signature or effect validation.
//! A supported carrier does not imply that every operation on that carrier is supported.
//! Provider calls decline by resolved route identity when the caller supplies the matching
//! interner, so a remaining refusal names the exact host delegation it refuses.
//!
//! Gap slugs distinguish subset, policy, layout and ABI failures; shape text describes the
//! offending construct for driver diagnostics and focused rejection fixtures. This module
//! returns facts without printing diagnostics, changing MIR, reading files or calling tools.
//! [`crate::emit_object`] and [`crate::emit_jit`] use the reachable verdict before preparing
//! lowering metadata; the package layer separately qualifies native conversation routes
//! collected by `sermo_opened_routes` and supplies the runtime implementations.

pub(crate) mod opaque_map;

#[cfg(test)]
#[path = "capability/opaque_map_test.rs"]
mod opaque_map_test;

use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_mir_core::visit::MirVisitor;
use radix_mir_core::{
    MirAggregate, MirAggregateKind, MirBinOp, MirCallee, MirCollectionOp, MirConstant,
    MirConversion, MirDeviceBlockOp, MirEdgePolicy, MirFunction, MirFunctionId,
    MirFunctionSignature, MirIntrinsic, MirLiftOp, MirLocal, MirOperand, MirOptionChainLink,
    MirOptionOp, MirParam, MirPlace, MirProgram, MirProjection, MirProvider, MirProviderKind,
    MirRuntimeCall, MirSermoOp, MirStatement, MirStatementKind, MirTemp, MirTerminator,
    MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueKind,
};
use radix_mir_validate::ValidatedMir;
use radix_types::vocabulary::{CapabilityGap, Lowerability};
use radix_types::{BitsWidth, Primitive, SemanticMutability, Type, TypeId, TypeTable};

/// Diagnostic category for late emission failures that name no construct of their own.
/// A pre-pass subset gap carries its own `clif_<construct>_not_yet` slug instead.
/// This is a diagnostic slug, not a list of supported features or a MIR validation error.
pub const SLUG_CLIF_SUBSET: &str = "clif-subset";
/// Diagnostic category for shapes excluded by target policy, such as device operations.
/// Distinct from an implementation gap: adding a representation alone does not admit them.
pub const SLUG_CLIF_POLICY: &str = "clif-policy";

/// Device-session facts for a JIT program whose embedder installs the bridge symbols
/// ([`crate::abi::device`]).
///
/// Passing `Some` route admits dense tensor host values, the tensor collection operations,
/// shape checks and extent reads, and routes calls to the listed device functions through
/// the bridge's device-call symbol instead of lowering their bodies; those bodies are
/// neither classified nor emitted. The embedder owns the session behind the symbols and
/// must keep every listed function dispatchable for the image's life. Passing `None`
/// keeps every device shape refused exactly as object emission refuses it: the bridge
/// exists only inside an embedding process, never in a linked artifact.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceRoute {
    /// Functions the bridge dispatches, by program function ID: explicit compute-stage
    /// kernels and admitted whole-call entries. Calls to them lower to
    /// [`crate::abi::device::DEVICE_CALL`]; their bodies are skipped.
    pub dispatch_targets: FxHashSet<MirFunctionId>,
    /// Host function entries whose invocations are reported to the device bridge.
    pub counted_functions: FxHashSet<MirFunctionId>,
    /// Optional host prelaunch check function paired with each dispatch target.
    pub prelaunch_checks: FxHashMap<MirFunctionId, MirFunctionId>,
    /// Why a declared kernel is absent from `dispatch_targets`, by program function ID, as
    /// the device session recorded it. A host call to such a kernel is refused with this
    /// reason rather than an anonymous shader-function gap.
    pub declined: FxHashMap<MirFunctionId, String>,
}

fn contains_mapping_point(types: &TypeTable, ty: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
    if !seen.insert(ty) {
        return false;
    }
    let contains = |id, seen: &mut FxHashSet<TypeId>| contains_mapping_point(types, id, seen);
    match types.get(ty) {
        Type::Point(space) => {
            crate::lower::is_mapping_space_ref(types, space)
                || types
                    .space_ref_base_domain(space)
                    .is_some_and(|domain| domain.axes.iter().any(|axis| contains(axis.ty, seen)))
        }
        Type::Alias(_, inner)
        | Type::Ref(_, inner)
        | Type::Option(inner)
        | Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Cursor(inner)
        | Type::Promise(inner)
        | Type::Atomic(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::BoundedQueue { element: inner, .. }
        | Type::BoundedStack { element: inner, .. }
        | Type::Heap { element: inner, .. }
        | Type::Tensor(inner, _)
        | Type::Field { element: inner, .. }
        | Type::Vector(inner, _)
        | Type::Matrix(inner, _)
        | Type::Sparse(inner, _)
        | Type::Range(inner, _) => contains(*inner, seen),
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => contains(*key, seen) || contains(*value, seen),
        Type::Tuple(fields) | Type::Union(fields) | Type::Intersection(fields) => {
            fields.iter().any(|id| contains(*id, seen))
        }
        Type::Record(fields) => fields.values().any(|id| contains(*id, seen)),
        Type::Func(signature) => {
            signature
                .params
                .iter()
                .any(|param| contains(param.ty, seen))
                || contains(signature.ret, seen)
                || signature.err.is_some_and(|id| contains(id, seen))
        }
        Type::Applied(base, args) => {
            contains(*base, seen)
                || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => contains(*id, seen),
                    _ => false,
                })
        }
        _ => false,
    }
}

/// Name a not-yet construct by its `clif_<construct>_not_yet` slug.
///
/// The construct is a literal so the slug stays `&'static str`; the shape remains owned
/// display text for the driver diagnostics and focused rejection fixtures.
macro_rules! gap_not_yet {
    ($construct:literal, $shape:expr) => {
        Gap::Subset {
            slug: concat!("clif_", $construct, "_not_yet"),
            shape: $shape.into(),
        }
    };
}

/// Internal classification of a diagnostic shape before assigning its public gap category.
enum Gap {
    /// No native implementation for this otherwise representable construct.
    Subset { slug: &'static str, shape: String },
    /// A target-policy exclusion, rather than an implementation to attempt.
    Policy(String),
    /// A semantic/layout fact needed to select a representation is unresolved.
    Layout(String),
    /// A call lacks an in-program definition or another required ABI fact.
    Abi(String),
}

impl Gap {
    /// Keep category selection centralized so the same shape has the same diagnostic slug.
    fn into_capability_gap(self) -> CapabilityGap {
        match self {
            Self::Subset { slug, shape } => CapabilityGap::UnsupportedMirShape { shape, slug },
            Self::Policy(shape) => CapabilityGap::TargetPolicyRejection {
                shape,
                slug: SLUG_CLIF_POLICY,
            },
            Self::Layout(shape) => CapabilityGap::MissingLayoutFact {
                shape,
                slug: "missing-layout-fact",
            },
            Self::Abi(shape) => CapabilityGap::MissingAbiFact {
                shape,
                slug: "missing-abi-fact",
            },
        }
    }
}

/// The four gap constructors with their resulting slugs, for the convention guard in
/// `capability_test`. A not-yet construct must carry `clif_<construct>_not_yet`; the policy,
/// layout and ABI constructors keep their own fixed slugs.
#[cfg(test)]
pub(crate) fn gap_constructor_slugs() -> Vec<(&'static str, &'static str)> {
    let not_yet = gap_not_yet!("construct", "shape").into_capability_gap();
    let policy = Gap::Policy("shape".to_owned()).into_capability_gap();
    let layout = Gap::Layout("shape".to_owned()).into_capability_gap();
    let abi = Gap::Abi("shape".to_owned()).into_capability_gap();
    vec![
        ("not_yet", not_yet.slug()),
        ("policy", policy.slug()),
        ("layout", layout.slug()),
        ("abi", abi.slug()),
    ]
}

/// Consuming MIR visitor that accumulates known CLIF capability gaps.
///
/// Borrows coherent types and callable signatures for one program. Construction is internal;
/// callers select the appropriate facts and scope through [`classify_clif_lowerability`],
/// [`classify_clif_reachable`] or [`classify_with_types`]. Gaps are not deduplicated, and the
/// first collected gap is the primary shape when the emission layer renders a refusal.
///
/// The inherited `MirVisitor` interface walks storage order, not CFG execution order.
/// Function-level checks precede parameters, locals, temporaries and blocks; statement
/// operands can add further occurrences of the same gap. Classification does not stop at
/// the first refusal, although a single recursive type check returns only its first gap.
pub struct ClifCapability<'a> {
    /// Semantic arena in which every inspected `MirType` must be meaningful.
    types: &'a TypeTable,
    /// Callable signatures the validation context carries (keyed by source
    /// `DefId`): the only place an `optional` parameter is still visible, since
    /// lowering inlines defaults at call sites and types bare-optionals as the
    /// plain parameter.
    signatures: &'a FxHashMap<DefId, MirFunctionSignature>,
    /// Source identities implemented by any function in the program, even outside the filter.
    function_sources: FxHashSet<DefId>,
    /// Functions whose signature has an omittable (`optional`) parameter. Lowering infers which
    /// of their parameters receive none from direct calls only, so taking one as a function
    /// value is refused.
    omittable: FxHashSet<MirFunctionId>,
    /// `Some` filters functions to the static reachable set; `None` inspects all functions.
    /// This filter does not restrict program-wide source and conversation-type collection.
    reachable: Option<FxHashSet<MirFunctionId>>,
    /// Device-session facts, or `None` when the target has no embedder bridge. See
    /// [`DeviceRoute`]; dispatch-target bodies are skipped before any body check.
    device: Option<&'a DeviceRoute>,
    /// The interner owning the program's symbols, when the caller supplies it. Present names
    /// provider-call routes in their gaps; absent keeps the generic provider decline shape.
    interner: Option<&'a Interner>,
    /// Semantic types of the conversation handles this program opens. The type
    /// table carries no `sermo` identity, so the handle is recognized by the
    /// `SermoOpen` result type it was opened as; a materializing conversion
    /// reads it back from the same program-wide table (a handle passed to a
    /// helper keeps that type).
    sermo_handles: FxHashSet<TypeId>,
    /// Declared types of the visited function's storage slots in declaration order, keyed by
    /// place base. Used for receiver checks that classify an operand through the slot it reads.
    slot_tys: Vec<(radix_mir_core::MirPlaceBase, MirType)>,
    /// Cursor producers whose current body is effect-free and eligible for eager materialization.
    eager_generators: FxHashSet<DefId>,
    /// Failable generator definitions; unstepped (eager) cursor streams over these remain refused.
    failable_generators: FxHashSet<DefId>,
    /// Dense host tensors that participate in a supported value conversion. This admits their
    /// carrier without admitting unrelated tensor construction or collection operations.
    host_tensors: FxHashSet<TypeId>,
    /// Wide temporaries proven to flow directly from a lift into a store.
    wide_store_tensors: FxHashSet<radix_mir_core::MirTempId>,
    /// Object artifacts link `runtime/clif` instead of the JIT embedder bridge, so embedder-only
    /// features (such as custom edge callbacks) remain refused by name.
    object_runtime: bool,
    /// Collected gap occurrences in visitor order; empty means no known refusal was found.
    gaps: Vec<CapabilityGap>,
    /// Whether the function being visited keeps every `b64 ↦ u64` conversion in an exact flow
    /// (see `lower::bit_pattern_admitted`); a conversion outside one is a gap.
    bit_pattern_ok: bool,
    /// Which functions pass an exact `u64` across a call as its pattern (see `PatternFacts`).
    patterns: crate::lower::PatternFacts,
    /// Direct register-matrix slots in the current function. Keep scalar/tensor slots out
    /// of this index so unrelated runtime calls never scan the function's entire slot table.
    matrix_places: Vec<radix_mir_core::MirPlaceBase>,
    /// Result temps of inbound sermo cursors whose values are never read. The MIR loop-lowering
    /// fast path consumes the receiver directly in repeated Receive calls, leaving this marker
    /// temp unused; every cursor result that escapes that shape must remain a named gap.
    unused_sermo_cursor_temps: FxHashSet<radix_mir_core::MirTempId>,
    /// Stepped cursor temps of the current function read only by their own walk (see
    /// `lower::stepped_walk_temps`): the shape the resumable-producer lowering takes.
    stepped_walk_temps: FxHashMap<radix_mir_core::MirTempId, DefId>,
    /// For every function source: why it cannot run as a resumable producer, or `None`.
    stepped_producers: FxHashMap<DefId, Option<&'static str>>,
    /// Every stored body uses intersection maps only as opaque handles.
    opaque_intersection_maps: bool,
}

/// Collect temporary slots read as operands, excluding statement destinations. A cursor result
/// temp read by any operation is not the private marker consumed by the inbound-frame loop path.
#[derive(Default)]
struct TempOperandUses(FxHashSet<radix_mir_core::MirTempId>);

impl MirVisitor for TempOperandUses {
    fn visit_operand(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Temp(temp) => {
                self.0.insert(*temp);
            }
            MirOperand::Place(place) => {
                if let radix_mir_core::MirPlaceBase::Temp(temp) = &place.base {
                    self.0.insert(*temp);
                }
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => {}
        }
        radix_mir_core::visit::walk_operand(self, operand);
    }
}

/// The semantic types conversations are opened as, across the whole program.
///
/// Handles enter MIR only as a `SermoOpen` result, so its `return_ty` is the
/// handle identity available to a classifier that never sees the HIR builtin
/// `DefId` for `sermo`.
fn sermo_handle_types(program: &MirProgram) -> FxHashSet<TypeId> {
    let mut handles = FxHashSet::default();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                    && matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                {
                    handles.insert(call.return_ty.semantic_id());
                }
            }
        }
    }
    handles
}

fn generator_successors(kind: &MirTerminatorKind) -> Option<Vec<radix_mir_core::MirBlockId>> {
    Some(match kind {
        MirTerminatorKind::Return(_) => Vec::new(),
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::Switch { cases, default, .. } => cases
            .iter()
            .map(|case| case.target)
            .chain(std::iter::once(*default))
            .collect(),
        MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::TryCall { .. }
        | MirTerminatorKind::Unreachable => return None,
    })
}

fn generator_path_is_acyclic(
    function: &MirFunction,
    id: radix_mir_core::MirBlockId,
    active: &mut FxHashSet<radix_mir_core::MirBlockId>,
    done: &mut FxHashSet<radix_mir_core::MirBlockId>,
) -> bool {
    if done.contains(&id) {
        return true;
    }
    if !active.insert(id) {
        return false;
    }
    let Some(block) = function.block_by_id(id) else {
        return false;
    };
    let Some(next) = generator_successors(&block.terminator.kind) else {
        return false;
    };
    if !next
        .into_iter()
        .all(|target| generator_path_is_acyclic(function, target, active, done))
    {
        return false;
    }
    active.remove(&id);
    done.insert(id);
    true
}

/// Eager collection is safe only for a non-failing, effect-free producer whose control-flow
/// graph is acyclic. The collector ABI drains the generator before the consumer runs, so a
/// possible cycle or producer effect would change laziness, termination, or interleaving.
fn generator_can_be_materialized(function: &MirFunction) -> bool {
    if !function.is_generator || function.is_async || function.error_ty.is_some() {
        return false;
    }
    for block in &function.blocks {
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::Call { .. } => return false,
                MirStatementKind::RuntimeCall { destination, call }
                    if !matches!(call.intrinsic, MirIntrinsic::Suspend)
                        || destination
                            .as_ref()
                            .is_some_and(|place| !place.projections.is_empty()) =>
                {
                    return false;
                }
                MirStatementKind::Assign { place, .. }
                | MirStatementKind::Construct {
                    destination: place, ..
                } if !place.projections.is_empty() => return false,
                _ => {}
            }
        }
    }
    let mut active = FxHashSet::default();
    let mut done = FxHashSet::default();
    function
        .blocks
        .iter()
        .all(|block| generator_path_is_acyclic(function, block.id, &mut active, &mut done))
}

/// A source identity is materializable only when it resolves to one safe generator body.
#[must_use]
pub(crate) fn finite_pure_generator_source(program: &MirProgram, source: DefId) -> bool {
    let mut matches = program
        .functions
        .iter()
        .filter(|function| function.source == Some(source));
    let Some(function) = matches.next() else {
        return false;
    };
    matches.next().is_none() && generator_can_be_materialized(function)
}

/// Collect static reachability edges: direct calls, function constants and cursor producers.
///
/// Indirect callees are not resolved by value-flow analysis. The shared value walker visits
/// a closure's environment operand but not its body function ID, so this collector does not
/// discover that edge; the later lowering still checks any body it actually emits.
struct DirectCallees<'a> {
    /// One body per source identity; repeated sources retain the last stored function.
    sources: &'a FxHashMap<DefId, MirFunctionId>,
    /// Encountered edges, including repeats; the reachability worklist deduplicates IDs.
    found: Vec<MirFunctionId>,
}

impl MirVisitor for DirectCallees<'_> {
    /// Preserve statically named callees without guessing the target of an indirect call.
    /// Continue into environment/value operands, where a function constant may add an edge.
    fn visit_callee(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Function(id) => self.found.push(*id),
            MirCallee::Definition { source, .. } => {
                if let Some(id) = self.sources.get(source) {
                    self.found.push(*id);
                }
            }
            MirCallee::Closure(_) | MirCallee::Value(_) => {}
        }
        radix_mir_core::visit::walk_callee(self, callee);
    }

    /// Treat any function constant as an edge, even when it is stored rather than called.
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Constant(MirConstant::Function(id)) = operand {
            self.found.push(*id);
        }
        radix_mir_core::visit::walk_operand(self, operand);
    }

    /// Include intrinsic body and cursor producer edges, as well as ordinary operands.
    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        if let MirIntrinsic::HostLaneLaunch(launch) = &call.intrinsic {
            self.found.push(launch.body);
        }
        if let MirIntrinsic::CursorStream(stream) = &call.intrinsic
            && let Some(id) = self.sources.get(&stream.callee)
        {
            self.found.push(*id);
        }
        radix_mir_core::visit::walk_runtime_call(self, call);
    }
}

/// Collect device admission edges, including closure bodies and all specializations of
/// a referenced definition. Function constants encountered in reached bodies are address-taken
/// targets, including constants used directly as value callees.
#[must_use]
pub fn device_reachability_edges(
    program: &MirProgram,
    entries: &[MirFunctionId],
) -> Vec<MirFunctionId> {
    #[derive(Default)]
    struct Edges {
        functions: Vec<MirFunctionId>,
        definitions: Vec<DefId>,
    }
    impl MirVisitor for Edges {
        fn visit_callee(&mut self, callee: &MirCallee) {
            match callee {
                MirCallee::Closure(closure) => self.functions.push(closure.function),
                MirCallee::Definition { source, .. } => self.definitions.push(*source),
                _ => {}
            }
            radix_mir_core::visit::walk_callee(self, callee);
        }
        fn visit_value(&mut self, value: &radix_mir_core::MirValue) {
            if let radix_mir_core::MirValueKind::Closure(closure) = &value.kind {
                self.functions.push(closure.function);
            }
            radix_mir_core::visit::walk_value(self, value);
        }
        fn visit_operand(&mut self, operand: &MirOperand) {
            if let MirOperand::Constant(MirConstant::Function(id)) = operand {
                self.functions.push(*id);
            }
            radix_mir_core::visit::walk_operand(self, operand);
        }
    }
    let mut edges = Edges::default();
    for function in program
        .functions
        .iter()
        .filter(|function| entries.contains(&function.id))
    {
        edges.visit_function(function);
    }
    edges
        .functions
        .extend(program.functions.iter().filter_map(|function| {
            function
                .source
                .filter(|source| edges.definitions.contains(source))
                .map(|_| function.id)
        }));
    edges.functions
}

/// Follow host calls and address-taken closure/function bodies for device admission.
#[must_use]
pub fn device_reachable_from_entries(
    program: &MirProgram,
    entries: &[MirFunctionId],
) -> FxHashSet<MirFunctionId> {
    let mut reached = reachable_from_entries_with_device(program, entries, None);
    loop {
        let before = reached.len();
        let roots: Vec<_> = reached.iter().copied().collect();
        reached.extend(device_reachability_edges(program, &roots));
        let roots: Vec<_> = reached.iter().copied().collect();
        reached.extend(reachable_from_entries_with_device(program, &roots, None));
        if reached.len() == before {
            return reached;
        }
    }
}

/// Follow the collector's static edges from an optional program-scoped entry ID.
///
/// `None` yields an empty set. The seen set terminates recursion and duplicate edges; a
/// missing function ID stays in the set but has no body to walk. Definition-source lookup
/// keeps one function per `DefId`, so this is not specialization-aware call resolution.
#[must_use]
pub fn reachable_from(
    program: &MirProgram,
    entry: Option<MirFunctionId>,
) -> FxHashSet<MirFunctionId> {
    reachable_from_with_device(program, entry, None)
}

#[must_use]
pub fn reachable_from_with_device(
    program: &MirProgram,
    entry: Option<MirFunctionId>,
    device: Option<&DeviceRoute>,
) -> FxHashSet<MirFunctionId> {
    let entries = entry.into_iter().collect::<Vec<_>>();
    reachable_from_entries_with_device(program, &entries, device)
}

/// Follow the collector's static edges from every program-scoped entry ID in `entries`.
#[must_use]
pub fn reachable_from_entries_with_device(
    program: &MirProgram,
    entries: &[MirFunctionId],
    device: Option<&DeviceRoute>,
) -> FxHashSet<MirFunctionId> {
    let sources: FxHashMap<DefId, MirFunctionId> = program
        .functions
        .iter()
        .filter_map(|function| function.source.map(|source| (source, function.id)))
        .collect();
    let mut seen = FxHashSet::default();
    let mut work: Vec<MirFunctionId> = entries.to_vec();
    while let Some(id) = work.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(prelaunch) = device.and_then(|route| route.prelaunch_checks.get(&id).copied()) {
            work.push(prelaunch);
        }
        // WHY: An admitted device dispatch target executes on the device session, never on the
        // host; `ClifCapability::visit_function` checks only its marshaled signature and
        // `lower_module` routes host calls through the device bridge without lowering its body.
        // Walking its body here pulls device-only helper kernels (such as scalar decode helpers
        // in imported library modules) into host reachability and spuriously rejects them.
        if device.is_some_and(|route| route.dispatch_targets.contains(&id)) {
            continue;
        }
        let Some(function) = program.functions.iter().find(|function| function.id == id) else {
            continue;
        };
        let mut collector = DirectCallees {
            sources: &sources,
            found: Vec::new(),
        };
        collector.visit_function(function);
        work.extend(collector.found);
    }
    seen
}

/// Admit only private i128 lift temporaries immediately consumed by an integer tensor store.
/// Other uses retain the existing refusal, including locals, calls and projected reads.
fn wide_store_tensors(
    types: &TypeTable,
    function: &MirFunction,
) -> FxHashSet<radix_mir_core::MirTempId> {
    let is_wide = |ty: MirType| match types.get(ty.semantic_id()) {
        Type::Tensor(element, _) => crate::lower::is_wide_tensor_element(types, *element),
        _ => false,
    };
    if !function.temps.iter().any(|temp| is_wide(temp.ty)) {
        return FxHashSet::default();
    }
    if function.params.iter().any(|p| is_wide(p.ty))
        || function.locals.iter().any(|p| is_wide(p.ty))
        || is_wide(function.return_ty)
    {
        return FxHashSet::default();
    }
    let uses = crate::lower::fast_store::TempUses::collect(function);
    let mut result = FxHashSet::default();
    for temp in function.temps.iter().filter(|temp| is_wide(temp.ty)) {
        if uses.read_count(temp.id) != 1 || uses.write_count(temp.id) != 1 {
            return FxHashSet::default();
        }
        let found = function.blocks.iter().any(|block| {
            block.statements.windows(2).any(|pair| {
                let MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } = &pair[0].kind
                else {
                    return false;
                };
                if place.base != radix_mir_core::MirPlaceBase::Temp(temp.id)
                    || !place.projections.is_empty()
                    || call.return_ty != temp.ty
                    || !matches!(
                        call.intrinsic,
                        MirIntrinsic::TensorLift(
                            MirLiftOp::Add
                                | MirLiftOp::Sub
                                | MirLiftOp::Mul
                                | MirLiftOp::Div
                                | MirLiftOp::Mod
                        ) | MirIntrinsic::Collection(
                            MirCollectionOp::TensorAdd
                                | MirCollectionOp::TensorSub
                                | MirCollectionOp::TensorMul
                                | MirCollectionOp::TensorDiv
                        )
                    )
                {
                    return false;
                }
                let MirStatementKind::RuntimeCall { call: store, .. } = &pair[1].kind else {
                    return false;
                };
                let MirIntrinsic::Convert(conversion) = &store.intrinsic else {
                    return false;
                };
                conversion.source_ty == temp.ty
                    && conversion.params.is_empty()
                    && conversion.recovery.is_none()
                    && conversion.recovery_block.is_none()
                    && crate::lower::tensor_integer_store(types, conversion).is_some()
                    && matches!(store.args.as_slice(), [MirOperand::Temp(id)] if *id == temp.id)
            })
        });
        if !found {
            return FxHashSet::default();
        }
        result.insert(temp.id);
    }
    result
}

impl<'a> ClifCapability<'a> {
    /// The gap shape for a reachable compute-shader function the host would have to lower.
    ///
    /// With a device route, the function is a kernel the session did not take as a
    /// dispatch target: the shape names it and carries the session's reason when one was
    /// recorded. Without a route, object emission names the shader and states that it cannot
    /// dispatch device kernels. The host-only fixture API may still lack an interner, in which
    /// case the function name is omitted.
    fn shader_function_shape(&self, function: &MirFunction) -> String {
        let name = match (function.name, self.interner) {
            (Some(name), Some(interner)) => format!(" `{}`", interner.resolve(name)),
            _ => String::new(),
        };
        let Some(device) = self.device else {
            return format!(
                "shader function{name} requires a device dispatch route; CLIF object emission cannot dispatch device kernels"
            );
        };
        match device.declined.get(&function.id) {
            Some(reason) => {
                format!("shader function{name} was not admitted to the device: {reason}")
            }
            None => format!("shader function{name} was not admitted to the device"),
        }
    }

    /// Start with no gaps and no reachability filter; program-wide identities are filled later.
    /// `interner` names provider routes when supplied; `None` keeps the generic decline shape.
    /// `device` admits bridge-backed device shapes; `None` keeps them policy refusals.
    fn new(
        types: &'a TypeTable,
        signatures: &'a FxHashMap<DefId, MirFunctionSignature>,
        interner: Option<&'a Interner>,
        device: Option<&'a DeviceRoute>,
        object_runtime: bool,
    ) -> Self {
        Self {
            types,
            signatures,
            function_sources: FxHashSet::default(),
            omittable: FxHashSet::default(),
            reachable: None,
            device,
            interner,
            sermo_handles: FxHashSet::default(),
            slot_tys: Vec::new(),
            eager_generators: FxHashSet::default(),
            failable_generators: FxHashSet::default(),
            host_tensors: FxHashSet::default(),
            object_runtime,
            wide_store_tensors: FxHashSet::default(),
            gaps: Vec::new(),
            bit_pattern_ok: true,
            patterns: crate::lower::PatternFacts::default(),
            matrix_places: Vec::new(),
            unused_sermo_cursor_temps: FxHashSet::default(),
            stepped_walk_temps: FxHashMap::default(),
            stepped_producers: FxHashMap::default(),
            opaque_intersection_maps: false,
        }
    }

    /// Find dense tensor types directly involved in conversion forms the CLIF lowering serves
    /// through the host bridge. A tensor's type alone does not grant the rest of the device API.
    fn host_tensor_types(types: &TypeTable, program: &MirProgram) -> FxHashSet<TypeId> {
        let mut tensors = FxHashSet::default();
        for function in &program.functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                        continue;
                    };
                    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                        continue;
                    };
                    if conversion.store.is_some() {
                        continue;
                    }
                    let source = conversion.source_ty.semantic_id();
                    let target = conversion.target_ty.semantic_id();
                    let peel_aliases = |mut type_id| {
                        while let Type::Alias(_, inner) = types.get(type_id) {
                            type_id = *inner;
                        }
                        type_id
                    };
                    let source_type = peel_aliases(source);
                    let target_type = peel_aliases(target);
                    let tensor_conversion =
                        crate::lower::shaped_conversion::supported(types, conversion)
                            || crate::lower::tensor_bytes_conversion(types, source, target)
                                .is_some()
                            || crate::lower::bytes_tensor_conversion(types, source, target)
                                .is_some()
                            || crate::lower::bytes_view_tensor_conversion(types, source, target)
                                .is_some()
                            || crate::lower::flat_tensor_conversion(types, source, target)
                                .is_some()
                            || crate::lower::tensor_array_conversion(types, source, target)
                                .is_some()
                            || crate::lower::tensor_word_list_conversion(types, source, target)
                                .is_some()
                            || crate::lower::words_tensor_conversion(types, source, target)
                                .is_some()
                            || crate::lower::tensor_representation_conversion(
                                types, source, target,
                            )
                            || crate::lower::tensor_float_conversion(types, source, target)
                                .is_some()
                            || crate::lower::tensor_integer_conversion(types, source, target)
                                .is_some()
                            || crate::lower::is_tensor_float_to_int(types, source, target)
                            || (matches!(types.get(source_type), Type::Tensor(..))
                                && matches!(
                                    types.get(target_type),
                                    Type::Primitive(Primitive::Value)
                                ));
                    if !tensor_conversion {
                        continue;
                    }
                    for candidate in [source_type, target_type] {
                        if matches!(types.get(candidate), Type::Tensor(..)) {
                            tensors.insert(candidate);
                        }
                    }
                }
            }
        }
        tensors
    }

    /// Axis reductions are implemented for rank-two dense f32/f64 tensors only; keep other
    /// element policies out of the JIT route instead of admitting a bridge trap.
    fn tensor_sum_axis_supported(&self, call: &MirRuntimeCall) -> bool {
        let Some(receiver) = call.args.first() else {
            return false;
        };
        let base = match receiver {
            MirOperand::Temp(id) => radix_mir_core::MirPlaceBase::Temp(*id),
            MirOperand::Place(place) if place.projections.is_empty() => place.base.clone(),
            _ => return false,
        };
        let Some((_, receiver_ty)) = self
            .slot_tys
            .iter()
            .find(|(candidate, _)| *candidate == base)
        else {
            return false;
        };
        let Type::Tensor(source_element, source_shape) = self
            .types
            .get(self.resolve_alias(receiver_ty.semantic_id()))
        else {
            return false;
        };
        if !matches!(
            self.types.get_index(*source_shape),
            radix_types::IndexExpr::Tuple(axes) if axes.len() == 2
        ) {
            return false;
        }
        let float_element = |element: TypeId| {
            matches!(
                self.types.get(self.resolve_alias(element)),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(
                        Primitive::Float,
                        radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                    )
            )
        };
        let Type::Tensor(result_element, _) = self
            .types
            .get(self.resolve_alias(call.return_ty.semantic_id()))
        else {
            return false;
        };
        float_element(*source_element) && float_element(*result_element)
    }

    /// Inspect `program` using this classifier's borrowed facts and optional function filter.
    ///
    /// Consumes the visitor so results cannot leak between programs. The program must use the
    /// same type/signature identities used at construction; this method does not validate it.
    /// Program-wide source and conversation-handle facts are collected even for a filtered
    /// walk. Returns `Lowerability::Capable` when no gap was recorded, otherwise a nonempty
    /// `Lowerability::Rejected` vector in visitor order, including repeated gap occurrences.
    /// This walk checks known backend exclusions, not MIR well-formedness or host routes.
    ///
    /// # Panics
    ///
    /// An inspected out-of-range semantic type ID panics in type-table lookup. Terminating
    /// alias/reference chains are a precondition, not an invariant enforced by this walk.
    #[must_use]
    pub fn classify_program(mut self, program: &MirProgram) -> Lowerability {
        self.function_sources = program
            .functions
            .iter()
            .filter_map(|function| function.source)
            .collect();
        self.omittable = program
            .functions
            .iter()
            .filter(|function| {
                function
                    .source
                    .and_then(|source| self.signatures.get(&source))
                    .is_some_and(|signature| signature.params.iter().any(|param| param.optional))
            })
            .map(|function| function.id)
            .collect();
        self.eager_generators = program
            .functions
            .iter()
            .filter_map(|function| {
                function
                    .source
                    .filter(|source| finite_pure_generator_source(program, *source))
            })
            .collect();
        self.failable_generators = program
            .functions
            .iter()
            .filter(|function| function.is_generator && function.error_ty.is_some())
            .filter_map(|function| function.source)
            .collect();
        self.stepped_producers = program
            .functions
            .iter()
            .filter_map(|function| function.source)
            .map(|source| {
                (
                    source,
                    crate::lower::stepped_producer_refusal(program, source),
                )
            })
            .collect();
        self.sermo_handles = sermo_handle_types(program);
        self.host_tensors = Self::host_tensor_types(self.types, program);
        self.patterns = crate::lower::PatternFacts::of_program(self.types, program);
        self.opaque_intersection_maps =
            opaque_map::safe_program(self.types, program, self.device)
                && !program.functions.iter().any(|function| {
                    function
                        .source
                        .and_then(|source| self.signatures.get(&source))
                        .is_some_and(|signature| {
                            function.params.iter().zip(&signature.params).any(
                                |(param, declared)| {
                                    declared.optional
                                        && opaque_map::opaque_map(self.types, param.ty).is_some()
                                },
                            )
                        })
                });
        self.visit_program(program);
        if self.gaps.is_empty() {
            Lowerability::Capable
        } else {
            Lowerability::Rejected(self.gaps)
        }
    }

    /// Retain every occurrence so first-gap order is not changed by deduplication here.
    fn record(&mut self, gap: Gap) {
        self.gaps.push(gap.into_capability_gap());
    }

    /// Find the first known representation gap for a semantic type, recursively if needed.
    ///
    /// `None` means no gap was found, not that all uses of the type can be emitted. Nominal
    /// structs/enums are accepted without expanding their fields here; lowering reads that
    /// metadata separately. This check does not require or validate the `MirType` layout ID.
    /// Recursion follows container members and aliases without a visited set. `Promissum`
    /// is checked as its payload, async cursors reuse the list carrier, and failable promises
    /// are refused; that distinction is a carrier decision, not evidence that async execution
    /// works.
    fn type_gap(&self, ty: MirType) -> Option<Gap> {
        match self.types.get(ty.semantic_id()) {
            Type::Primitive(
                Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal
                | Primitive::Bool
                | Primitive::Void
                | Primitive::Never
                | Primitive::String
                | Primitive::Ascii
                | Primitive::Regex
                | Primitive::Match
                | Primitive::Json
                | Primitive::Value
                | Primitive::Instant
                | Primitive::None
                | Primitive::Unknown,
            )
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::Bits(_)
            | Type::Complex(_)
            | Type::Pages { .. }
            | Type::SizedInstant(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_) => None,
            Type::SizedNumeric(Primitive::Float, width) if width.is_float() => None,
            Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } if width.is_float() => {
                None
            }
            Type::SizedNumeric(..) => Some(gap_not_yet!("sized_numeric", "sized numeric value")),
            Type::PolicyFloat(..) | Type::RangedFloat { .. } => {
                Some(gap_not_yet!("policy_float", "policy float value"))
            }
            Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => {
                // Lowering needs an already interned b8 identity for its list carrier;
                // classification cannot extend the borrowed semantic arena to create one.
                crate::lower::byte_element(self.types)
                    .is_none()
                    .then(|| gap_not_yet!("byte_buffer", "byte buffer value"))
            }
            // An unbounded queue is the list carrier; its drain accessors reuse the list entries.
            // The vector arm below computes the same gap but belongs to the tensor family, so
            // the domains stay separate arms.
            #[allow(clippy::match_same_arms)]
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Cursor(element)
            | Type::AsyncCursor(element, _)
            | Type::Queue(element)
            | Type::Stack(element)
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => self.type_gap(MirType::semantic(*element)),
            Type::Heap { .. } => Some(gap_not_yet!(
                "priority_heap",
                "priority heap (Rust host only)"
            )),
            Type::Map(key, value) | Type::Ledger(key, value) => self.map_type_gap(*key, *value),
            Type::Set(element) => self.type_gap(MirType::semantic(*element)),
            Type::Record(fields) => fields
                .values()
                .find_map(|field| self.type_gap(MirType::semantic(*field))),
            Type::Tuple(elements) => elements
                .iter()
                .find_map(|element| self.type_gap(MirType::semantic(*element))),
            Type::Point(space_ref) if crate::lower::is_mapping_space_ref(self.types, space_ref) => {
                crate::lower::mapping_point_fields(self.types)
                    .is_none()
                    .then(|| gap_not_yet!("point_mapping_payload", "mapping point payload type"))
            }
            Type::Point(space_ref) => self.types.space_ref_base_domain(space_ref).map_or_else(
                || Some(gap_not_yet!("point_domain", "point space domain")),
                |domain| {
                    domain
                        .axes
                        .iter()
                        .find_map(|axis| self.type_gap(MirType::semantic(axis.ty)))
                },
            ),
            Type::Union(members) => {
                if let Some(inner) = self.types.nullable_inner(ty.semantic_id()) {
                    if matches!(
                        self.types.get(self.resolve_alias(inner)),
                        Type::Option(_) | Type::Union(_)
                    ) {
                        Some(gap_not_yet!("optional", "optional value"))
                    } else {
                        self.type_gap(MirType::semantic(inner))
                    }
                } else {
                    members
                        .iter()
                        .find_map(|member| self.union_member_gap(*member))
                }
            }
            Type::Intersection(_) => Some(gap_not_yet!("union", "union value")),
            Type::Option(inner) => match self.types.get(*inner) {
                Type::Option(_) => Some(gap_not_yet!("optional", "optional value")),
                _ => self.type_gap(MirType::semantic(*inner)),
            },
            Type::Func(sig) => self.function_type_gap(sig),
            // A read-only reference is the value it borrows; a mutable one is
            // only a shared handle for the kinds that are handles.
            Type::Ref(SemanticMutability::Mutable, inner) => self.mutable_reference_gap(*inner),
            Type::Ref(_, inner) | Type::Promise(inner) => self.type_gap(MirType::semantic(*inner)),
            Type::ModularWord(width) | Type::SaturatingWord(width)
                if width.integer_range().is_some() || width.is_wide_int() =>
            {
                None
            }
            Type::WitnessRangedInt { width, .. } if width.integer_range().is_some() => None,
            Type::RangedInt { width, lo, hi, .. }
                if crate::lower::supported_static_int_range(*width, *lo, *hi) =>
            {
                None
            }
            Type::ModularWord(_) => Some(gap_not_yet!("wrapping", "wrapping value")),
            Type::SaturatingWord(_) => Some(gap_not_yet!("saturating", "saturating value")),
            Type::PromiseFailable(_, _) => Some(gap_not_yet!("async_value", "async value")),
            Type::Range(element, _) => (!matches!(
                self.types.get(*element),
                Type::Primitive(Primitive::Int | Primitive::Signed)
            ))
            .then(|| gap_not_yet!("interval", "interval value")),
            Type::Field { .. } => Some(gap_not_yet!("field", "domain-indexed field")),
            Type::Vector(element, _) => self.type_gap(MirType::semantic(*element)),
            // Register matrices are row-major lists addressed by literal cells; a shape that is
            // not two literal axes has no list extent to lower.
            Type::Matrix(element, shape) => {
                if radix_mir_core::matrix_shape::literal_matrix_shape(*shape, self.types).is_none()
                {
                    Some(gap_not_yet!(
                        "matrix_non_literal_shape",
                        "matrix non-literal shape"
                    ))
                } else {
                    self.type_gap(MirType::semantic(*element))
                }
            }
            // Dense tensor handles also use the host bridge for flattening and open-data boxing,
            // independently of a device session. Device operations are still checked separately.
            // Wide tensors have no general bridge representation. Only the proven private
            // lift-to-store temporary may use the boxed wide carrier, whose store both host
            // routes export (the JIT bridge and the object archive's `tensor_store`).
            Type::Tensor(element, _)
                if crate::lower::is_wide_tensor_element(self.types, *element) =>
            {
                Some(Gap::Policy("device value (tensor)".to_owned()))
            }
            Type::Tensor(..) if self.host_tensors.contains(&ty.semantic_id()) => None,
            // The object route has no device session for tensor handles; retain the value family
            // in this policy refusal instead of lumping it in with other device payloads.
            // A vector element of dense scalar lanes is also carried (boxed vectors), so a
            // stencil state tensor crosses the bridge; its host element reads still decline.
            Type::Tensor(element, _) if self.device.is_some() => {
                (crate::lower::tensor_kind_code(self.types, *element).is_none()
                    && self.types.complex_float_format(*element).is_none()
                    && crate::lower::dense_vector_lanes(self.types, *element).is_none()
                    && crate::lower::optional_tensor_kind_code(self.types, *element).is_none()
                    && crate::lower::record_tensor_kind_code(self.types, *element).is_none()
                    && crate::lower::packed_tensor_kind_code(self.types, *element).is_none())
                .then(|| Gap::Policy("device value (tensor)".to_owned()))
            }
            Type::Tensor(..) => Some(Gap::Policy(
                "device value (tensor): conversion requires the device bridge".to_owned(),
            )),
            Type::Atomic(_) => Some(Gap::Policy("device value".to_owned())),
            // A policy slot is compiler metadata, not a device value: monomorphization can leave
            // one on a reachable body even though built-in resolutions have already become
            // immediate policy codes. A device route therefore admits the slot; without one the
            // value still belongs to the device family refusal. Atomic stays refused because it
            // needs a storage and synchronization contract no route supplies.
            Type::TensorEdgePolicy(_) if self.device.is_some() => None,
            Type::TensorEdgePolicy(_) => Some(Gap::Policy("device value".to_owned())),
            Type::Sparse(element, _) if self.device.is_some() => {
                crate::lower::tensor_kind_code(self.types, *element)
                    .is_none()
                    .then(|| Gap::Policy("sparse tensor element".to_owned()))
            }
            Type::Sparse(..) => Some(Gap::Policy("sparse tensor".to_owned())),
            Type::Rational => Some(gap_not_yet!("rational_type", "rational type")),
            Type::Param(_) | Type::Infer(_) | Type::InferUnion(_) | Type::Error => {
                Some(Gap::Layout("unresolved type".to_owned()))
            }
            Type::Applied(base, _)
                if matches!(self.types.get(*base), Type::Struct(_) | Type::Enum(_)) =>
            {
                None
            }
            Type::Alias(_, inner) => self.alias_type_gap(*inner),
            _ => Some(gap_not_yet!("type", "unsupported type")),
        }
    }

    /// Check key then value representation.
    fn map_type_gap(&self, key: TypeId, value: TypeId) -> Option<Gap> {
        self.type_gap(MirType::semantic(key))
            .or_else(|| self.type_gap(MirType::semantic(value)))
    }

    /// Admit only concrete synchronous function-value signatures whose components are supported.
    /// Reference wrappers on parameters describe passing mode, not a distinct value carrier.
    fn function_type_gap(&self, sig: &radix_types::FuncSig) -> Option<Gap> {
        if !sig.type_params.is_empty() || sig.is_async || sig.is_generator {
            return Some(gap_not_yet!("function", "function value"));
        }
        sig.params
            .iter()
            .find_map(|param| {
                let value = match self.types.get(param.ty) {
                    Type::Ref(_, inner) => *inner,
                    _ => param.ty,
                };
                self.type_gap(MirType::semantic(value))
            })
            .or_else(|| self.type_gap(MirType::semantic(sig.ret)))
            .or_else(|| {
                sig.err
                    .and_then(|err| self.type_gap(MirType::semantic(err)))
            })
    }

    /// Peel aliases before selecting a representation; unresolved targets remain layout gaps.
    /// An iterative alias-only walk avoids growing the stack for a long chain; it still
    /// assumes acyclic input, just like the recursive checks of container members.
    fn alias_type_gap(&self, inner: TypeId) -> Option<Gap> {
        let mut inner = inner;
        loop {
            match self.types.get(inner) {
                Type::Alias(_, next) => inner = *next,
                resolved => {
                    let probe = MirType::semantic(inner);
                    return match resolved {
                        Type::Param(_) | Type::Infer(_) | Type::Error => {
                            Some(Gap::Layout("unresolved type".to_owned()))
                        }
                        _ => self.type_gap(probe),
                    };
                }
            }
        }
    }

    /// Mutable references are admitted here only for the listed shared-handle containers.
    /// Other pointee kinds need a representation this type-level check does not provide.
    /// This immediate-pointee test does not peel aliases.
    fn mutable_reference_gap(&self, inner: TypeId) -> Option<Gap> {
        if matches!(
            self.types.get(inner),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Struct(_)
                | Type::Record(_)
                | Type::Map(..)
                | Type::Ledger(..)
                | Type::Set(_)
        ) {
            self.type_gap(MirType::semantic(inner))
        } else {
            Some(gap_not_yet!("reference", "reference value"))
        }
    }

    /// Exclude ambiguous/nested boxed members before checking each union payload's carrier.
    fn union_member_gap(&self, member: TypeId) -> Option<Gap> {
        if matches!(
            self.types.get(member),
            Type::Primitive(
                Primitive::None | Primitive::Unknown | Primitive::Json | Primitive::Value
            ) | Type::Option(_)
                | Type::Bits(_)
                | Type::Union(_)
        ) {
            return Some(gap_not_yet!("union", "union value"));
        }
        self.type_gap(MirType::semantic(member))
    }

    /// Short readable type-kind name for gap shapes, derived from the type's debug prefix.
    /// This loses field/argument details intentionally; it is not a source spelling, a
    /// serialization or a substitute for the semantic ID used in representation checks.
    fn kind_name(&self, ty: MirType) -> String {
        let debug = format!("{:?}", self.types.get(ty.semantic_id()));
        let end = debug.find(['(', '{', ' ']).unwrap_or(debug.len());
        let head = &debug[..end];
        if head == "Primitive" {
            let inner = debug[end..].trim_start_matches('(');
            let stop = inner.find([')', '(', '{']).unwrap_or(inner.len());
            return inner[..stop].to_owned();
        }
        head.to_owned()
    }

    /// Readable intrinsic name for gap shapes (family plus operation).
    /// Conversions include flavor, store/explicit posture and endpoint kinds; tensor math uses
    /// its canonical operation spelling. Other names use at most 64 characters of the debug head
    /// to keep embedded metadata out of diagnostics.
    fn intrinsic_name(&self, intrinsic: &MirIntrinsic) -> String {
        match intrinsic {
            MirIntrinsic::Convert(conversion) => format!(
                "Convert {:?} {} {}->{}",
                conversion.flavor,
                if conversion.store.is_some() {
                    "store"
                } else {
                    "explicit"
                },
                self.kind_name(conversion.source_ty),
                self.kind_name(conversion.target_ty),
            ),
            MirIntrinsic::Collection(MirCollectionOp::TensorMath(function)) => {
                format!("tensor {}", function.name())
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorMath2(function)) => {
                format!("tensor {}", function.name())
            }
            MirIntrinsic::ScaledContraction(_) => "ScaledContraction".to_owned(),
            MirIntrinsic::RoutedContraction(_) => "RoutedContraction".to_owned(),
            MirIntrinsic::Channel(op) => {
                // The family label is the operation type's own name without its
                // Rust wrapper affixes, so it stays the serialized `Sermo`.
                let family = stringify!(MirSermoOp);
                let family = family.strip_prefix("Mir").unwrap_or(family);
                let family = family.strip_suffix("Op").unwrap_or(family);
                format!("{family}({op:?})")
            }
            other => {
                let debug = format!("{other:?}");
                let end = debug.find(['{', ' ']).unwrap_or(debug.len());
                debug[..end].chars().take(64).collect()
            }
        }
    }

    /// Resolve aliases before checking a semantic type identity.
    fn resolve_alias(&self, mut id: TypeId) -> TypeId {
        while let Type::Alias(_, inner) = self.types.get(id) {
            id = *inner;
        }
        id
    }

    /// Whether `ty` resolves to a conversation-handle type this program opened.
    /// Recognition is by semantic identity, not by tracing the operand that produced a value;
    /// opens in filtered-out functions still contribute to this program-wide set.
    fn is_sermo_handle(&self, ty: MirType) -> bool {
        self.sermo_handles
            .contains(&self.resolve_alias(ty.semantic_id()))
    }

    /// A conversation handle materializing to a CLIF-supported value. The
    /// `SERMO_MATERIALIZE_*` family covers the scalar replies (`number`,
    /// signed fixed-width integers, `float` / `f32` / `f64`, `bivalens`, `text`),
    /// typed list replies (`list<T>` for single-word CLIF element carriers),
    /// open data, and the two epoch forms (`vacuum` drain, `instans`);
    /// every other target stays a named gap.
    fn sermo_materialization(&self, conversion: &MirConversion) -> bool {
        conversion.store.is_none()
            && self.is_sermo_handle(conversion.source_ty)
            && match self
                .types
                .get(self.resolve_alias(conversion.target_ty.semantic_id()))
            {
                Type::Primitive(
                    Primitive::Int
                    | Primitive::Signed
                    | Primitive::Float
                    | Primitive::Bool
                    | Primitive::String
                    | Primitive::Void
                    | Primitive::Instant
                    | Primitive::Value
                    | Primitive::Json,
                )
                | Type::SizedInstant(_)
                | Type::SizedNumeric(
                    Primitive::Int,
                    radix_types::NumericWidth::I8
                    | radix_types::NumericWidth::I16
                    | radix_types::NumericWidth::I32
                    | radix_types::NumericWidth::I64,
                )
                | Type::SizedNumeric(
                    Primitive::Float,
                    radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64,
                ) => true,
                Type::Array(element) | Type::BoundedArray { element, .. } => {
                    self.sermo_list_element_supported(*element)
                }
                _ => {
                    self.type_gap(conversion.target_ty).is_none()
                        && matches!(
                            crate::lower::rep_of(self.types, conversion.target_ty),
                            Ok(crate::lower::Rep::Opt
                                | crate::lower::Rep::Record
                                | crate::lower::Rep::Map
                                | crate::lower::Rep::Set
                                | crate::lower::Rep::Tuple)
                        )
                }
            }
    }

    /// Whether a conversation list materialization target `list<element>` can cross
    /// through the CLIF host runtime's tagged list carriers.
    fn sermo_list_element_supported(&self, element: TypeId) -> bool {
        let resolved = self.resolve_alias(element);
        if matches!(
            self.types.get(resolved),
            Type::Primitive(Primitive::String | Primitive::Int | Primitive::Signed)
                | Type::Bits(BitsWidth::B8)
        ) {
            return true;
        }
        let elem_ty = MirType::semantic(resolved);
        if self.type_gap(elem_ty).is_some() {
            return false;
        }
        matches!(
            crate::lower::rep_of(self.types, elem_ty),
            Ok(rep)
                if !matches!(
                    rep,
                    crate::lower::Rep::Unit
                        | crate::lower::Rep::ByteView
                        | crate::lower::Rep::ByteRef
                        | crate::lower::Rep::WideInt(_)
                ) && !matches!(rep, crate::lower::Rep::Bits(width) if width.is_wide())
        )
    }

    /// Whether the slot is directly `ignotum`, without alias expansion, and can omit storage.
    fn is_unknown(&self, ty: MirType) -> bool {
        matches!(
            self.types.get(ty.semantic_id()),
            Type::Primitive(Primitive::Unknown)
        )
    }

    /// Record at most one nested representation gap per requested type check.
    fn check_type(&mut self, ty: MirType) {
        if let Some(gap) = self.type_gap(ty) {
            self.record(gap);
        }
    }

    /// Only direct slots may use the proven opaque map carrier; recursive type checks
    /// still refuse the intersection, including nested maps and function values.
    fn check_slot_type(&mut self, ty: MirType) {
        if self.opaque_intersection_maps
            && let Some(map) = opaque_map::opaque_map(self.types, ty)
            && let Type::Map(key, _) = self.types.get(map)
        {
            if let Some(gap) = self.type_gap(MirType::semantic(*key)) {
                self.record(gap);
            }
        } else {
            self.check_type(ty);
        }
    }

    /// Reject unsupported constant families; scalar/string/function payloads need no work here.
    fn constant_gap(constant: &MirConstant) -> Option<Gap> {
        match constant {
            MirConstant::Int(_)
            | MirConstant::UInt(_)
            | MirConstant::Float(_)
            | MirConstant::Bool(_)
            | MirConstant::Unit
            | MirConstant::String(_)
            | MirConstant::Ascii(_)
            | MirConstant::Regex { .. }
            | MirConstant::Nil
            | MirConstant::Function(_)
            | MirConstant::Magnus(_)
            | MirConstant::Decimal { .. }
            | MirConstant::Bytes(_) => None,
            MirConstant::Rational { .. } => {
                Some(gap_not_yet!("rational_constant", "rational constant"))
            }
            MirConstant::ShapeSize { .. } => Some(Gap::Policy("device constant".to_owned())),
        }
    }

    /// Separate host aggregate construction from device-only allocation shapes.
    fn aggregate_gap(&self, kind: &MirAggregateKind) -> Option<Gap> {
        match kind {
            MirAggregateKind::Tuple
            | MirAggregateKind::Array
            | MirAggregateKind::Map
            | MirAggregateKind::Set
            | MirAggregateKind::Record
            | MirAggregateKind::Struct(_)
            | MirAggregateKind::EnumVariant(_)
            | MirAggregateKind::ClosureEnvironment(_)
            | MirAggregateKind::SharedCell
            | MirAggregateKind::Interval { .. }
            | MirAggregateKind::Vector
            | MirAggregateKind::Matrix
            | MirAggregateKind::Complex
            | MirAggregateKind::Point
            | MirAggregateKind::Pages => None,
            // A dense tensor construct carries no elements (the interpreter admits
            // only the empty form); the bridge serves it. Sparse empties use
            // the same carrier, filled with zero at their declared shape.
            // Register matrices use ordinary host lists.
            MirAggregateKind::Tensor | MirAggregateKind::SparseTensor => {
                (self.device.is_none()).then(|| Gap::Policy("device construction".to_owned()))
            }
        }
    }

    /// Share the scalar and open-data allowlists without accepting arbitrary runtime intrinsics.
    fn supported_conversion(&self, intrinsic: &MirIntrinsic) -> bool {
        if let MirIntrinsic::Convert(conversion) = intrinsic
            && conversion.flavor == radix_mir_core::MirConversionFlavor::Shaped
        {
            return crate::lower::shaped_conversion::supported(self.types, conversion);
        }
        let scalar = self.supported_scalar_conversion(intrinsic);
        let open = self.supported_open_conversion(intrinsic);
        scalar || open
    }

    /// A collection-to-collection conversion whose `valor` elements use per-element defaults.
    fn dynamic_collection_default(&self, conversion: &MirConversion) -> bool {
        if conversion.store.is_some() || conversion.recovery.is_none() {
            return false;
        }
        match (
            self.types
                .get(self.resolve_alias(conversion.source_ty.semantic_id())),
            self.types
                .get(self.resolve_alias(conversion.target_ty.semantic_id())),
        ) {
            (Type::Array(from), Type::Array(to)) => {
                matches!(
                    self.types.get(self.resolve_alias(*from)),
                    Type::Primitive(Primitive::Value)
                ) && matches!(
                    self.types.get(self.resolve_alias(*to)),
                    Type::Primitive(Primitive::Int | Primitive::Signed)
                )
            }
            (Type::Map(from_key, from_value), Type::Map(to_key, to_value)) => {
                self.types.equals(*from_key, *to_key)
                    && matches!(
                        self.types.get(self.resolve_alias(*from_value)),
                        Type::Primitive(Primitive::Value)
                    )
                    && matches!(
                        self.types.get(self.resolve_alias(*to_value)),
                        Type::Primitive(Primitive::Int | Primitive::Signed)
                    )
            }
            _ => false,
        }
    }

    /// Admit known conversion families, reusing lowering predicates for representation decisions.
    /// Store conversions are handled separately by the runtime-call visitor.
    fn supported_scalar_conversion(&self, intrinsic: &MirIntrinsic) -> bool {
        let renders_text = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && !self.is_sermo_handle(conversion.source_ty)
                    && self.type_gap(conversion.source_ty).is_none()
                    && matches!(
                        self.types.get(conversion.target_ty.semantic_id()),
                        Type::Primitive(Primitive::String | Primitive::Ascii)
                    )
        );
        let set_to_list = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types.get(conversion.source_ty.semantic_id()),
                        Type::Set(_)
                    )
                    && matches!(
                        self.types.get(conversion.target_ty.semantic_id()),
                        Type::Array(_)
                    )
        );
        let numeric = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && (crate::lower::u64_value_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    ) || crate::lower::numeric_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some()
                        || crate::lower::optional_numeric_conversion(
                            self.types,
                            conversion.source_ty.semantic_id(),
                            conversion.target_ty.semantic_id(),
                        )
                        .is_some())
        );
        let dynamic_collection = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion) if self.dynamic_collection_default(conversion)
        ) || matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::dynamic_collection_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some()
        );
        let tensor_bytes = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::tensor_bytes_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some()
        );
        let sequence = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::sequence_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some()
        );
        let sermo_materialization = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion) if self.sermo_materialization(conversion)
        );
        // EDGE: `let T x ↤ narrowed` after a `not is none` test converts a struct onto its own
        // type; the record handle passes through unchanged, exactly as a plain copy does.
        let struct_identity = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && self.resolve_alias(conversion.source_ty.semantic_id())
                        == self.resolve_alias(conversion.target_ty.semantic_id())
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Struct(_)
                    )
        );
        let matrix = matches!(intrinsic, MirIntrinsic::Convert(conversion)
            if conversion.store.is_none()
                && crate::lower::matrix::matrix_conversion(self.types,
                    conversion.source_ty.semantic_id(), conversion.target_ty.semantic_id()));
        // An explicit owned copy-out of an immutable byte-list reference value (a checked sized
        // view or a `ref` byte-list parameter) into byte-list storage reads the window through
        // the borrowed carrier; it is the one conversion
        // allowed to copy a view, and every other view conversion decodes without a copy.
        let byte_list_copy_out = match intrinsic {
            MirIntrinsic::Convert(conversion) => {
                conversion.store.is_none()
                    && crate::lower::rep_of(self.types, conversion.source_ty).is_ok_and(|rep| {
                        matches!(
                            rep,
                            crate::lower::Rep::ByteRef | crate::lower::Rep::ByteView
                        )
                    })
                    && match self
                        .types
                        .get(self.resolve_alias(conversion.source_ty.semantic_id()))
                    {
                        Type::Ref(radix_types::SemanticMutability::Immutable, referent) => {
                            matches!(
                                crate::lower::sequence_conversion(
                                    self.types,
                                    *referent,
                                    conversion.target_ty.semantic_id(),
                                ),
                                Some(crate::lower::convert::Seq::Copy { .. })
                            )
                        }
                        _ => false,
                    }
            }
            _ => false,
        };
        matrix
            || renders_text
            || sermo_materialization
            || numeric
            || byte_list_copy_out
            || dynamic_collection
            || sequence
            || tensor_bytes
            || set_to_list
            || struct_identity
    }

    /// Admit the implemented boxing/unboxing routes for open data, not every type coercion.
    fn supported_open_conversion(&self, intrinsic: &MirIntrinsic) -> bool {
        let open_data = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types.get(conversion.source_ty.semantic_id()),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::Map(..)
                    )
                    && matches!(
                        self.types.get(conversion.target_ty.semantic_id()),
                        Type::Primitive(Primitive::Json | Primitive::Value)
                    )
        );
        let struct_to_valor = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types.get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Struct(_)
                    )
                    && matches!(
                        self.types.get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Primitive(Primitive::Value)
                    )
        );
        let tensor_to_valor = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types.get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Tensor(..)
                    )
                    && matches!(
                        self.types.get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Primitive(Primitive::Value)
                    )
        );
        // The same box unboxed as a map: the payload tag decides at run time
        // (`value.get`'s narrowing, the `processus:lege` carrier read).
        let open_map = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && (matches!(self.types.get(self.resolve_alias(conversion.source_ty.semantic_id())), Type::Primitive(Primitive::Json | Primitive::Value))
                        || self.types.nullable_inner(conversion.source_ty.semantic_id()).is_some_and(|inner| matches!(self.types.get(self.resolve_alias(inner)), Type::Primitive(Primitive::Value))))
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Map(..)
                    )
        );
        // A leaf opener is typed `value` in HIR while the operand keeps its
        // own scalar representation, so the `SermoSetOpener` conversion is an
        // identity at the type table. It boxes the payload the shims read, so
        // it is not the open-data gap the list and map conversions name.
        let open_identity = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && self.resolve_alias(conversion.source_ty.semantic_id())
                        == self.resolve_alias(conversion.target_ty.semantic_id())
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Primitive(Primitive::Json | Primitive::Value)
                    )
        );
        // A `value` or `json` document decoded as a struct: the emitter walks the target's
        // fields with the interpreter's missing-field policy (a `json` origin fails on a missing
        // required field); `valor` structs of collections use the dedicated decoder in the
        // store lowering.
        let open_struct = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types.get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Primitive(Primitive::Value | Primitive::Json)
                    )
                    && matches!(
                        self.types.get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Struct(_)
                    )
        );
        // A json document read as `value` shares its box: `value` accepts every document, so
        // the conversion checks nothing (the reverse, `value ↦ json`, validates the document).
        let json_as_value = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Primitive(Primitive::Json)
                    )
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Primitive(Primitive::Value)
                    )
        );
        // `value ↦ list<value>` copies the document's list; the runner's element extraction
        // onto `value` is the identity, so no element is checked. Other element types extract
        // (and may fail) one element at a time, which has no native route yet.
        let open_list = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && (matches!(self.types.get(self.resolve_alias(conversion.source_ty.semantic_id())), Type::Primitive(Primitive::Value))
                        || self.types.nullable_inner(conversion.source_ty.semantic_id()).is_some_and(|inner| matches!(self.types.get(self.resolve_alias(inner)), Type::Primitive(Primitive::Value))))
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Array(element) | Type::BoundedArray { element, .. }
                            if matches!(
                                self.types.get(self.resolve_alias(*element)),
                                Type::Primitive(
                                    Primitive::Value
                                        | Primitive::Int | Primitive::Signed
                                        | Primitive::Float
                                        | Primitive::Bool
                                        | Primitive::String
                                        | Primitive::Ascii
                                ) | Type::Bits(BitsWidth::B8)
                                    | Type::Struct(_)
                                    | Type::Array(_)
                            )
                    )
        );
        // `value ↦ list<b8>` reads a list of byte values into a fresh byte list; every other
        // payload, and every element outside the byte range, is the conversion's failure.
        let open_bytes = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Primitive(Primitive::Value)
                    )
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Array(element)
                            if matches!(
                                self.types.get(self.resolve_alias(*element)),
                                Type::Bits(BitsWidth::B8)
                            )
                    )
        );
        // A struct read as `json` becomes an object of its fields; the lowering declines a field of
        // a kind it does not build.
        let struct_as_json = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Struct(_)
                    )
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Primitive(Primitive::Json)
                    )
        );
        // `value ↦ json` checks the document (finite numbers under any RFC 8259 root) and shares its box.
        let value_as_json = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && (matches!(
                        self.types.get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Primitive(Primitive::Value)
                    ) || matches!(
                        self.types.get(self.resolve_alias(conversion.source_ty.semantic_id())),
                        Type::Option(inner) if matches!(self.types.get(self.resolve_alias(*inner)), Type::Primitive(Primitive::Value))
                    ))
                    && matches!(
                        self.types
                            .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                        Type::Primitive(Primitive::Json)
                    )
        );
        let words = matches!(
            intrinsic,
            MirIntrinsic::Convert(conversion)
                if crate::lower::convert::words_conversion_supported(self.types, conversion)
                    || crate::lower::convert::pages_conversion_supported(self.types, conversion)
                    || crate::lower::complex::complex_conversion_supported(self.types, conversion)
        );
        open_data
            || words
            || struct_to_valor
            || tensor_to_valor
            || open_identity
            || json_as_value
            || value_as_json
            || open_map
            || open_struct
            || open_list
            || open_bytes
            || struct_as_json
    }

    /// Operation-level collection allowlist; operand-specific constraints may still decline late.
    fn supported_collection(op: MirCollectionOp) -> bool {
        matches!(
            op,
            MirCollectionOp::Length
                | MirCollectionOp::Append
                | MirCollectionOp::AppendEncodedBytes { .. }
                | MirCollectionOp::IsEmpty
                | MirCollectionOp::Index
                | MirCollectionOp::Contains
                | MirCollectionOp::Find
                | MirCollectionOp::Reverse
                | MirCollectionOp::Sort
                | MirCollectionOp::TopK
                | MirCollectionOp::Argsort
                | MirCollectionOp::Put
                | MirCollectionOp::Delete
                | MirCollectionOp::Keys
                | MirCollectionOp::Values
                | MirCollectionOp::AppendImmutable
                | MirCollectionOp::Sum
                | MirCollectionOp::Compare
                | MirCollectionOp::SortByKeys
                | MirCollectionOp::Uppercase
                | MirCollectionOp::Lowercase
                | MirCollectionOp::Trim
                | MirCollectionOp::StartsWith
                | MirCollectionOp::EndsWith
                | MirCollectionOp::Split
                | MirCollectionOp::Join
                | MirCollectionOp::Replace
                | MirCollectionOp::Slice
                | MirCollectionOp::SliceFrom
                | MirCollectionOp::TextSliceBytes
                | MirCollectionOp::TextByteLen
                | MirCollectionOp::ByteViewChecked
                | MirCollectionOp::Take
                | MirCollectionOp::TakeLast
                | MirCollectionOp::DropFirst
                | MirCollectionOp::First
                | MirCollectionOp::Last
                | MirCollectionOp::RemoveFirst
                | MirCollectionOp::RemoveLast
                | MirCollectionOp::ReverseInPlace
                | MirCollectionOp::Floor
                | MirCollectionOp::Ceiling
                | MirCollectionOp::Round
                | MirCollectionOp::Truncate
                | MirCollectionOp::CordCursor
                | MirCollectionOp::TextEscape
                | MirCollectionOp::RegexMatches
                | MirCollectionOp::RegexFind
                | MirCollectionOp::RegexFindAll
                | MirCollectionOp::RegexSplit
                | MirCollectionOp::RegexReplace
                | MirCollectionOp::RegexReplaceEach
                | MirCollectionOp::MatchText
                | MirCollectionOp::MatchStart
                | MirCollectionOp::MatchEnd
                | MirCollectionOp::MatchGroup
                | MirCollectionOp::MatchNamed
                | MirCollectionOp::Absolute
                | MirCollectionOp::Signum
                | MirCollectionOp::Minimum
                | MirCollectionOp::Maximum
                | MirCollectionOp::Approximate
                | MirCollectionOp::Atan2
                | MirCollectionOp::Hypot
                | MirCollectionOp::Ldexp
                | MirCollectionOp::Fma
                | MirCollectionOp::ArgMax
                | MirCollectionOp::ArgMin
                | MirCollectionOp::SinCos
                | MirCollectionOp::ScalarMath(_)
                | MirCollectionOp::Union
                | MirCollectionOp::Intersection
                | MirCollectionOp::Difference
                | MirCollectionOp::SymmetricDifference
                | MirCollectionOp::IsSubset
                | MirCollectionOp::IsSuperset
                | MirCollectionOp::IsStrictSubset
                | MirCollectionOp::IsStrictSuperset
        ) || Self::supported_lift_or_interval(op)
    }

    /// Lifted elementwise and interval operations use dedicated lowering rather than scalar calls.
    fn supported_lift_or_interval(op: MirCollectionOp) -> bool {
        matches!(
            op,
            MirCollectionOp::ArrayAdd
                | MirCollectionOp::ArraySub
                | MirCollectionOp::ArrayMul
                | MirCollectionOp::ArrayDiv
                | MirCollectionOp::ArrayMod
                | MirCollectionOp::ArrayTrueDiv
                | MirCollectionOp::ArrayNeg
                | MirCollectionOp::ArrayAnd
                | MirCollectionOp::ArrayOr
                | MirCollectionOp::ArrayNot
                | MirCollectionOp::ArrayLt
                | MirCollectionOp::ArrayGt
                | MirCollectionOp::ArrayLtEq
                | MirCollectionOp::ArrayGtEq
                | MirCollectionOp::ArrayValueEq
                | MirCollectionOp::ArrayValueNotEq
                | MirCollectionOp::IntervalLength
                | MirCollectionOp::IntervalContains
                | MirCollectionOp::IntervalClamp
                | MirCollectionOp::IntervalIntersect
                | MirCollectionOp::IntervalUnion
                | MirCollectionOp::IntervalMaterialize
        )
    }

    /// Reject value-level shapes independently of operand traversal and bit-operation typing.
    fn value_gap(&self, value: &MirValue) -> Option<Gap> {
        match &value.kind {
            MirValueKind::Option(MirOptionOp::Chain { link, .. })
                if !matches!(
                    link,
                    MirOptionChainLink::Field(_) | MirOptionChainLink::Index(_)
                ) && !matches!(
                    link,
                    MirOptionChainLink::Call {
                        callee: MirCallee::Value(_),
                        ..
                    } | MirOptionChainLink::Call {
                        callee: MirCallee::Function(_),
                        ..
                    }
                ) && !matches!(
                    link,
                    MirOptionChainLink::Call {
                        callee: MirCallee::Definition { type_args, .. },
                        ..
                    } if type_args.is_empty()
                ) =>
            {
                Some(gap_not_yet!("optional_chain", "optional chain"))
            }
            MirValueKind::Operand(_)
            | MirValueKind::Unary { .. }
            | MirValueKind::Binary { .. }
            | MirValueKind::Closure(_)
            | MirValueKind::Option(_) => None,
            MirValueKind::TensorExtent { .. } => {
                // An extent read on a tensor value the bridge carries; the receiver's own
                // storage was type-checked where it is declared. Without a route the value
                // stays a named policy refusal.
                self.device
                    .is_none()
                    .then(|| Gap::Policy("device value".to_owned()))
            }
        }
    }
}

impl MirVisitor for ClifCapability<'_> {
    /// Apply function-scope exclusions before walking declarations and blocks.
    /// Source signature metadata supplies optionality erased from the parameter's plain type;
    /// missing source/signature entries skip that check rather than proving non-optionality.
    fn visit_function(&mut self, function: &MirFunction) {
        self.wide_store_tensors = wide_store_tensors(self.types, function);
        self.slot_tys = function
            .params
            .iter()
            .map(|p| (radix_mir_core::MirPlaceBase::Local(p.local), p.ty))
            .chain(
                function
                    .locals
                    .iter()
                    .map(|p| (radix_mir_core::MirPlaceBase::Local(p.id), p.ty)),
            )
            .chain(
                function
                    .temps
                    .iter()
                    .map(|p| (radix_mir_core::MirPlaceBase::Temp(p.id), p.ty)),
            )
            .collect();
        self.matrix_places = self
            .slot_tys
            .iter()
            .filter(|(_, ty)| {
                matches!(
                    self.types.get(self.resolve_alias(ty.semantic_id())),
                    Type::Matrix(..)
                )
            })
            .map(|(base, _)| base.clone())
            .collect();
        let mut cursor_uses = TempOperandUses::default();
        for block in &function.blocks {
            cursor_uses.visit_block(block);
        }
        self.unused_sermo_cursor_temps = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| {
                let MirStatementKind::RuntimeCall {
                    destination: Some(destination),
                    call,
                } = &statement.kind
                else {
                    return None;
                };
                if !matches!(
                    call.intrinsic,
                    MirIntrinsic::Channel(MirSermoOp::Cursor { .. })
                ) || !destination.projections.is_empty()
                {
                    return None;
                }
                let radix_mir_core::MirPlaceBase::Temp(temp) = destination.base else {
                    return None;
                };
                (!cursor_uses.0.contains(&temp)).then_some(temp)
            })
            .collect();
        self.stepped_walk_temps = crate::lower::stepped_walk_temps(function);
        self.bit_pattern_ok =
            crate::lower::bit_pattern_admitted(self.types, function, &self.patterns);
        if let Some(reachable) = &self.reachable
            && !reachable.contains(&function.id)
        {
            return;
        }
        // A dispatch target's body belongs to the device session, not this lowering:
        // its lane builtins, guard shapes and nested reductions are device-form facts
        // the bridge never asks generated host code to represent. Signature types are
        // still checked below, since host call sites marshal those very values.
        if self
            .device
            .is_some_and(|device| device.dispatch_targets.contains(&function.id))
        {
            // A host tuple handle is not a device mapping-point ABI. The device
            // session must not gain support merely because CLIF can store one.
            let mapping_point = |ty: MirType| {
                contains_mapping_point(self.types, ty.semantic_id(), &mut FxHashSet::default())
            };
            if mapping_point(function.return_ty)
                || function.error_ty.is_some_and(mapping_point)
                || function.params.iter().any(|param| mapping_point(param.ty))
            {
                self.record(Gap::Policy("device mapping point ABI".to_owned()));
            }
            if let Some(source) = function.source
                && let Some(signature) = self.signatures.get(&source)
                && signature.params.iter().any(|param| param.optional)
            {
                self.record(gap_not_yet!(
                    "optional_parameter_omission",
                    "optional parameter omission"
                ));
            }
            self.check_type(function.return_ty);
            if let Some(error_ty) = function.error_ty {
                self.check_type(error_ty);
            }
            for param in &function.params {
                self.check_type(param.ty);
            }
            return;
        }
        // An `optional` parameter's omitted calls either inline a default (coalesce), so the
        // slot only receives values, or pass none under the parameter's own type (bare
        // `optional`). Lowering holds a parameter some direct call passes none-like as an
        // optional box; only a function-value use (below) stays refused.
        if function.shader_stage.is_some() {
            self.record(Gap::Policy(self.shader_function_shape(function)));
        }
        self.check_type(function.return_ty);
        if let Some(error_ty) = function.error_ty {
            self.check_type(error_ty);
        }
        radix_mir_core::visit::walk_function(self, function);
    }

    /// A sermo cursor's handle-backed `List` carrier is valid only for the direct inbound-loop
    /// lowering, where the cursor-result temp is deliberately unused and each condition pulls a
    /// frame from the original receiver. Any observable result would otherwise reach list code.
    fn visit_stmt(&mut self, statement: &MirStatement) {
        if let MirStatementKind::RuntimeCall { destination, call } = &statement.kind
            && matches!(
                call.intrinsic,
                MirIntrinsic::Channel(MirSermoOp::Cursor { .. })
            )
        {
            let direct_pull = destination.as_ref().is_some_and(|place| {
                place.projections.is_empty()
                    && matches!(place.base, radix_mir_core::MirPlaceBase::Temp(temp)
                        if self.unused_sermo_cursor_temps.contains(&temp))
            });
            if !direct_pull {
                self.record(gap_not_yet!(
                    "sermo_inbound_cursor",
                    "sermo inbound cursor stream"
                ));
            }
        }
        // A stepped stream is lazy in the oracle: materializing it would change what the
        // program prints and hang on an unbounded producer under `break`. A producer that
        // is not provably finite and effect-free runs as a resumable producer, one `cede`
        // per walk step, which takes only a walk whose cursor temp nothing else reads.
        // An unstepped (eager) cursor stream over a failable generator stays refused.
        if let MirStatementKind::RuntimeCall { destination, call } = &statement.kind
            && let MirIntrinsic::CursorStream(stream) = &call.intrinsic
        {
            if (!stream.stepped || self.eager_generators.contains(&stream.callee))
                && self.failable_generators.contains(&stream.callee)
            {
                self.record(gap_not_yet!(
                    "failable_generator_function",
                    "failable generator function"
                ));
            } else if stream.stepped && !self.eager_generators.contains(&stream.callee) {
                let walk = destination.as_ref().is_some_and(|place| {
                    place.projections.is_empty()
                        && matches!(place.base, radix_mir_core::MirPlaceBase::Temp(temp)
                            if self.stepped_walk_temps.get(&temp) == Some(&stream.callee))
                });
                if walk {
                    // A callee with no body in this program resolves like an ambiguous one.
                    let refusal = self
                        .stepped_producers
                        .get(&stream.callee)
                        .copied()
                        .unwrap_or(Some("stepped cursor stream of an ambiguous producer"));
                    if let Some(reason) = refusal {
                        self.record(gap_not_yet!("stepped_cursor_stream", reason.to_owned()));
                    }
                } else {
                    self.record(gap_not_yet!(
                        "stepped_cursor_stream",
                        crate::lower::STEPPED_SHAPE_GAP.to_owned()
                    ));
                }
            }
        }
        radix_mir_core::visit::walk_stmt(self, statement);
    }

    /// Check access-mode ABI hazards separately from whether the value has a carrier.
    fn visit_param(&mut self, param: &MirParam) {
        self.check_slot_type(param.ty);
    }

    /// Inspect declared local carriers, except unknown slots for which no storage is needed.
    // An unknown-typed slot (a catch binding on a path nothing reaches) has no
    // storage; a use of it declines when it is lowered.
    fn visit_local(&mut self, local: &MirLocal) {
        if !self.is_unknown(local.ty) {
            self.check_slot_type(local.ty);
        }
    }

    /// Give compiler temporaries the same unknown-slot exception as locals.
    fn visit_temp(&mut self, temp: &MirTemp) {
        if !self.is_unknown(temp.ty)
            && !(self.device.is_some() && self.wide_store_tensors.contains(&temp.id))
        {
            self.check_slot_type(temp.ty);
        }
    }

    /// Reject value forms and bit-operation result kinds before examining their operands.
    /// This is not a general type check on every value result; declarations and targeted
    /// operation predicates supply the representation checks used by this pre-pass.
    fn visit_value(&mut self, value: &MirValue) {
        if let Some(gap) = self.value_gap(value) {
            self.record(gap);
        }
        let bit_op = match &value.kind {
            MirValueKind::Binary { op, .. } => matches!(
                op,
                MirBinOp::BitAnd
                    | MirBinOp::BitOr
                    | MirBinOp::BitXor
                    | MirBinOp::Shl
                    | MirBinOp::Shr
            ),
            MirValueKind::Unary { op, .. } => *op == MirUnOp::BitNot,
            _ => false,
        };
        // Support follows the declared result kind, not just the bitwise opcode:
        // numeric integer carriers and explicitly sized raw-bit carriers take different paths.
        let integer_result = matches!(
            &value.kind,
            MirValueKind::Binary { .. } | MirValueKind::Unary { .. }
        ) && self.type_gap(value.ty).is_none()
            && matches!(
                self.types.get(value.ty.semantic_id()),
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, _)
                    | Type::ModularWord(_)
                    | Type::SaturatingWord(_)
            );
        if bit_op
            && !integer_result
            && !matches!(
                self.types.get(value.ty.semantic_id()),
                Type::Bits(_) | Type::Pages { .. } | Type::Complex(_)
            )
        {
            self.record(gap_not_yet!("bit_operation", "bit operation"));
        }
        radix_mir_core::visit::walk_value(self, value);
    }

    /// Constants can need a refusal independent of their destination's declared type.
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Constant(constant) = operand
            && let Some(gap) = Self::constant_gap(constant)
        {
            self.record(gap);
        }
        if let MirOperand::Constant(MirConstant::Function(id)) = operand
            && self.omittable.contains(id)
        {
            self.record(gap_not_yet!(
                "optional_parameter_omission",
                "optional parameter omission"
            ));
        }
        radix_mir_core::visit::walk_operand(self, operand);
    }

    /// Record one gap for an unsupported projection chain, then inspect its index operands.
    /// Field identity, bounds and resulting types remain validation/lowering obligations.
    fn visit_place(&mut self, place: &MirPlace) {
        let invalid_matrix = matches!(
            place.projections.first(),
            Some(MirProjection::MatrixCell { .. })
        ) && !self.matrix_places.contains(&place.base);
        if invalid_matrix
            || place.projections.iter().any(|projection| {
                !matches!(
                    projection,
                    MirProjection::Index(_)
                        | MirProjection::ProvenIndex(_)
                        | MirProjection::VectorLane(_)
                        | MirProjection::MatrixCell { .. }
                        | MirProjection::Field(_)
                        | MirProjection::VariantField { .. }
                        | MirProjection::ClosureCapture { .. }
                        | MirProjection::ComplexPart(_)
                        | MirProjection::SharedCell
                )
            })
        {
            self.record(gap_not_yet!("place_projection", "place projection"));
        }
        radix_mir_core::visit::walk_place(self, place);
    }

    /// Apply named exceptional refusals before broader family-level admission rules.
    /// Every path still visits arguments and conversion recovery/default operands: accepting
    /// an intrinsic family must not hide an unsupported constant or projection nested in it.
    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        // The upper half of `u64` does not fit the `i64` carrier, so a pattern read as `u64` is
        // admitted only where every value derived from it stays exact; anywhere else the
        // conversion is an explicit refusal even for a small runtime payload (accepting based on
        // constant values would make target support depend on folding).
        if let MirIntrinsic::Convert(conversion) = &call.intrinsic
            && conversion.store.is_none()
            && ((matches!(
                self.types
                    .get(self.resolve_alias(conversion.source_ty.semantic_id())),
                Type::Bits(radix_types::BitsWidth::B64)
            ) && matches!(
                self.types
                    .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                Type::Primitive(Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U64)
            )) || crate::lower::bytes_u64_read(
                self.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            ) || (matches!(
                self.types
                    .get(self.resolve_alias(conversion.source_ty.semantic_id())),
                Type::Primitive(Primitive::String | Primitive::Ascii)
            ) && matches!(
                self.types
                    .get(self.resolve_alias(conversion.target_ty.semantic_id())),
                Type::Primitive(Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U64)
            )))
        {
            if !self.bit_pattern_ok {
                self.record(gap_not_yet!(
                    "b64_to_u64_conversion",
                    "b64 to u64 conversion"
                ));
            }
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        // A store carries its own narrowing policy. Admitting its supported source/target
        // carriers here leaves policy-specific checks to the conversion lowering.
        if let MirIntrinsic::Convert(conversion) = &call.intrinsic
            && conversion.store.is_some()
            && self.type_gap(conversion.source_ty).is_none()
            && self.type_gap(conversion.target_ty).is_none()
        {
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        // A provider call is a host delegation this target has no implementation route for;
        // the decline names the exact provider identity when the owning interner is supplied,
        // so a remaining refusal is identifiable without the MIR dump.
        // The `processus::argv` kernel provider is served by either the runtime or the device
        // bridge from the captured program arguments, as the interpreter does.
        let process_argv = matches!(&call.intrinsic, MirIntrinsic::Provider(provider)
            if provider.kind == MirProviderKind::Kernel(radix_mir_core::KernelModule::Process)
                && self.interner.is_some_and(|interner| interner.resolve(provider.name) == "argv"));
        let native_cli = self.object_runtime
            && matches!(&call.intrinsic, MirIntrinsic::Provider(provider)
            if provider.kind == MirProviderKind::Kernel(radix_mir_core::KernelModule::Process)
                && provider.module.is_empty()
                && self.interner.is_some_and(|interner| {
                    matches!(
                        interner.resolve(provider.name),
                        radix_runtime_contract::clif_cli::RECORD_PROVIDER
                            | radix_runtime_contract::clif_cli::SUBCOMMAND_RECORD_PROVIDER
                            | radix_runtime_contract::clif_cli::DISPATCH_PROVIDER
                    )
                }));
        if let MirIntrinsic::Provider(provider) = &call.intrinsic
            && !process_argv
            && !native_cli
        {
            let shape = match self.interner {
                Some(interner) => {
                    format!("provider call {}", provider_route(provider, interner))
                }
                None => "runtime call Provider".to_owned(),
            };
            self.record(gap_not_yet!("provider_call", shape));
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        if process_argv || native_cli {
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        if matches!(
            call.intrinsic,
            MirIntrinsic::Collection(
                MirCollectionOp::TensorGet
                    | MirCollectionOp::TensorSet
                    | MirCollectionOp::TensorShape
                    | MirCollectionOp::TensorFlatten
            )
        ) && call.args.first().is_some_and(|operand| match operand {
            MirOperand::Temp(id) => self
                .matrix_places
                .contains(&radix_mir_core::MirPlaceBase::Temp(*id)),
            MirOperand::Place(place) if place.projections.is_empty() => {
                self.matrix_places.contains(&place.base)
            }
            _ => false,
        }) {
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        if self.object_runtime
            && matches!(
                &call.intrinsic,
                MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom { .. })
            )
        {
            self.record(Gap::Policy(
                "tensor edge custom policy (unavailable on clif object runtime)".to_owned(),
            ));
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        // The host row bridge preserves the interpreter's completed-cell policy for
        // f32/f64 reductions. Other element kinds remain a named refusal rather than
        // entering the bridge's floating accumulator.
        if self.device.is_some()
            && matches!(
                call.intrinsic,
                MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis)
            )
            && !self.tensor_sum_axis_supported(call)
        {
            self.record(Gap::Policy(
                "tensor sum axis requires rank-2 f32/f64 tensors".to_owned(),
            ));
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        // Bridge-backed device operations: the tensor collection operations, a byte image decoded
        // to a tensor, a tensor copied out as a list, checked shape obligations. A route is required, and the shape-check descriptor encoding has
        // no opcode for field-axis expressions, so those stay named refusals. Scan and
        // reduction declarations are not host operations here: a whole-call wrapper is
        // itself a dispatch target (its body skipped above), and anything else keeps
        // the family refusal.
        if self.device.is_some() {
            let admitted = matches!(
                &call.intrinsic,
                MirIntrinsic::Collection(
                    MirCollectionOp::TensorCreate
                        | MirCollectionOp::TensorFlatten
                        | MirCollectionOp::TensorFromFlat
                        | MirCollectionOp::TensorGet
                        | MirCollectionOp::TensorSet
                        | MirCollectionOp::TensorFill
                        | MirCollectionOp::TensorCopyInto
                        | MirCollectionOp::TensorSliceView
                        | MirCollectionOp::TensorTopk
                        | MirCollectionOp::TensorReshape
                        | MirCollectionOp::TensorExpand
                        | MirCollectionOp::TensorShift
                        | MirCollectionOp::TensorTranspose
                        | MirCollectionOp::TensorMaterialize
                        | MirCollectionOp::TensorShape
                        | MirCollectionOp::TensorMean
                        | MirCollectionOp::TensorSumAxis
                        | MirCollectionOp::TensorMath(_)
                        | MirCollectionOp::TensorMath2(_)
                        | MirCollectionOp::TensorLdexp
                        | MirCollectionOp::TensorFma
                        | MirCollectionOp::TensorRelu
                        | MirCollectionOp::TensorGelu
                        | MirCollectionOp::TensorSoftmax
                        | MirCollectionOp::TensorCausalMaskedSoftmax
                        | MirCollectionOp::TensorRmsNorm
                        | MirCollectionOp::TensorLayerNorm
                        | MirCollectionOp::TensorCruxEntropia
                        | MirCollectionOp::TensorRank
                        | MirCollectionOp::SparseGet
                        | MirCollectionOp::SparseSet
                        | MirCollectionOp::SparseDensify
                        | MirCollectionOp::SparseNonzeroCount
                        | MirCollectionOp::TensorSliceNd
                        | MirCollectionOp::TensorConcat
                        | MirCollectionOp::TensorSliceAxis
                        | MirCollectionOp::TensorSlice
                        | MirCollectionOp::TensorNorm
                        | MirCollectionOp::TensorGather
                        | MirCollectionOp::TensorIndexedGather
                        | MirCollectionOp::TensorIndexedScatter
                        | MirCollectionOp::TensorRope
                        | MirCollectionOp::TensorRopeHalf
                        | MirCollectionOp::TensorAdd
                        | MirCollectionOp::TensorSub
                        | MirCollectionOp::TensorMul
                        | MirCollectionOp::TensorDiv
                        | MirCollectionOp::TensorNeg
                        | MirCollectionOp::TensorMatMul
                        | MirCollectionOp::TensorMax
                        | MirCollectionOp::TensorMin
                ) | MirIntrinsic::TensorPermute(_)
                    | MirIntrinsic::RoutedContraction(_)
            ) || matches!(
                &call.intrinsic,
                MirIntrinsic::ScaledContraction(contract)
                    if crate::lower::scaled_contraction_supported(self.types, contract, call)
            ) || matches!(
                &call.intrinsic,
                MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(_))
            ) || matches!(
                &call.intrinsic,
                MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom { .. })
            ) || matches!(
                &call.intrinsic,
                MirIntrinsic::Collection(MirCollectionOp::TensorMath(
                    radix_types::MirMathFunction::Sqrt | radix_types::MirMathFunction::Cbrt,
                ))
            ) || (matches!(
                self.types
                    .get(self.resolve_alias(call.return_ty.semantic_id())),
                Type::Tensor(..)
            ) && matches!(
                &call.intrinsic,
                MirIntrinsic::Collection(MirCollectionOp::Maximum | MirCollectionOp::Minimum)
            )) || matches!(
                &call.intrinsic,
                MirIntrinsic::TensorLift(
                    MirLiftOp::WholeEq
                        | MirLiftOp::WholeNotEq
                        | MirLiftOp::Add
                        | MirLiftOp::Sub
                        | MirLiftOp::Mul
                        | MirLiftOp::Div
                        | MirLiftOp::Mod
                        | MirLiftOp::Neg
                        | MirLiftOp::TrueDiv
                        | MirLiftOp::Max
                        | MirLiftOp::Min
                        | MirLiftOp::Eq
                        | MirLiftOp::NotEq
                        | MirLiftOp::Lt
                        | MirLiftOp::Gt
                        | MirLiftOp::LtEq
                        | MirLiftOp::GtEq
                        | MirLiftOp::Not
                        | MirLiftOp::And
                        | MirLiftOp::Or
                        | MirLiftOp::Coalesce
                )
            ) || (matches!(
                &call.intrinsic,
                MirIntrinsic::TensorLift(MirLiftOp::Select)
            ) && matches!(
                self.types
                    .get(self.resolve_alias(call.return_ty.semantic_id())),
                Type::Tensor(..)
            )) || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
            if conversion.store.is_none()
                && crate::lower::tensor_representation_conversion(
                    self.types,
                    conversion.source_ty.semantic_id(),
                    conversion.target_ty.semantic_id(),
                ))
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::flat_tensor_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some())
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::tensor_identity_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    ))
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::tensor_array_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some())
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && (crate::lower::tensor_word_list_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some()
                        || crate::lower::words_tensor_conversion(
                            self.types,
                            conversion.source_ty.semantic_id(),
                            conversion.target_ty.semantic_id(),
                        )
                        .is_some()))
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::bytes_tensor_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some())
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && crate::lower::bytes_view_tensor_conversion(
                        self.types,
                        conversion.source_ty.semantic_id(),
                        conversion.target_ty.semantic_id(),
                    )
                    .is_some())
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                    if (conversion.params.is_empty()
                        && crate::lower::tensor_float_conversion(
                            self.types, conversion.source_ty.semantic_id(),
                            conversion.target_ty.semantic_id()).is_some())
                        || (conversion.store.is_none()
                            && conversion.params.is_empty()
                            && conversion.recovery.is_none()
                            && crate::lower::tensor_integer_conversion(
                                self.types, conversion.source_ty.semantic_id(),
                                conversion.target_ty.semantic_id()).is_some())
                        || (conversion.recovery.is_none()
                            && crate::lower::tensor_float_to_int_conversion(
                                self.types,
                                self.interner,
                                conversion.source_ty.semantic_id(),
                                conversion.target_ty.semantic_id(),
                                &conversion.params,
                            )
                            .is_some()))
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                    if crate::lower::tensor_integer_store(self.types, conversion).is_some())
                || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.store.is_none()
                    && (crate::lower::tensor_identity_conversion(
                        self.types, conversion.source_ty.semantic_id(), conversion.target_ty.semantic_id(),
                    ) || crate::lower::numeric_tensor_retag(
                        self.types, conversion.source_ty.semantic_id(), conversion.target_ty.semantic_id(),
                    )))
                || matches!(&call.intrinsic, MirIntrinsic::TensorShapeCheck(check)
                if crate::abi::project_shape_check(check, &call.args)
                    .is_some_and(|(check, _)| crate::abi::encode_shape_check(&check).is_some()))
                || matches!(&call.intrinsic, MirIntrinsic::TensorShapeSize(expression)
                    if crate::abi::project_shape_size(expression, &call.args)
                        .is_some_and(|(expression, _)| crate::abi::encode_shape_size(&expression).is_some()));
            if admitted {
                radix_mir_core::visit::walk_runtime_call(self, call);
                return;
            }
        }
        // A plain device handled block takes a failable kernel's fault at the call, so its
        // enter/exit markers are bookkeeping on this target, like the eligibility markers;
        // the synchronizing delivery point completes queued work through the bridge. An
        // omnia region queues faults for its handler and routes them through the bridge's
        // block stack, which only a device route has: without one it stays a named gap.
        if matches!(
            &call.intrinsic,
            MirIntrinsic::DeviceBlock(op)
                if self.device.is_some() || !matches!(op, MirDeviceBlockOp::Enter { omnia: true, .. })
        ) {
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        // Conversation-to-value conversion is materialization, not ordinary scalar display.
        // The conversion predicate recognizes only reply shapes with a lowering path; other
        // operations can pass this family-level gate and still be refused by the emitter.
        if self.supported_conversion(&call.intrinsic)
            || matches!(
                &call.intrinsic,
                MirIntrinsic::CharClassification(_) | MirIntrinsic::TextBytesView
            )
            || matches!(
                &call.intrinsic,
                MirIntrinsic::TypeCheck(op)
                    if crate::lower::member_tests(self.types, op.ty.semantic_id()).is_some()
            )
            || matches!(
                call.intrinsic,
                MirIntrinsic::FormatString { .. }
                    | MirIntrinsic::FormatValue { .. }
                    | MirIntrinsic::CursorStream(_)
                    // The eligibility scope marker is runner-only bookkeeping
                    // over ordinary `do` control flow; like the device
                    // fault-delivery markers it is erased on this target.
                    | MirIntrinsic::EligibilityScope(_)
                    | MirIntrinsic::HostLaneLaunch(_)
                    | MirIntrinsic::Assert
                    | MirIntrinsic::Panic
                    | MirIntrinsic::Abort
                    | MirIntrinsic::Complex(_)
                    | MirIntrinsic::WordBit(_)
                    | MirIntrinsic::ShapedCompare(_)
                    | MirIntrinsic::Suspend
                    | MirIntrinsic::Duplicate
                    | MirIntrinsic::ReadAll
                    | MirIntrinsic::ChannelOpen
                    | MirIntrinsic::ChannelSetOpener
                    | MirIntrinsic::Channel(
                        MirSermoOp::SendView
                            | MirSermoOp::ReceiveView
                            | MirSermoOp::DrainCursor
                            | MirSermoOp::ReleaseStorage
                            | MirSermoOp::Send
                            | MirSermoOp::Flush
                            | MirSermoOp::Finish
                            | MirSermoOp::Receive { .. }
                            | MirSermoOp::Cursor { .. }
                            | MirSermoOp::Close
                            | MirSermoOp::CloseFailed
                            | MirSermoOp::CloseError,
                    )
            )
            || matches!(&call.intrinsic, MirIntrinsic::Collection(op) if Self::supported_collection(*op))
        {
            radix_mir_core::visit::walk_runtime_call(self, call);
            return;
        }
        let name = self.intrinsic_name(&call.intrinsic);
        self.record(gap_not_yet!("runtime_call", format!("runtime call {name}")));
        radix_mir_core::visit::walk_runtime_call(self, call);
    }

    /// Classify construction policy independently of the field operands it contains.
    fn visit_aggregate(&mut self, aggregate: &MirAggregate) {
        if let Some(gap) = self.aggregate_gap(&aggregate.kind) {
            self.record(gap);
        }
        radix_mir_core::visit::walk_aggregate(self, aggregate);
    }

    /// Refuse a definition call unless some body in the whole program owns that source ID.
    /// This establishes presence only, not unique specialization or signature compatibility.
    /// Indirect calls are left to lowering; their environment/value operands are still walked.
    fn visit_callee(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Definition { source, .. } => {
                if !self.function_sources.contains(source) {
                    self.record(Gap::Abi("external definition call".to_owned()));
                }
            }
            MirCallee::Function(_) | MirCallee::Closure(_) | MirCallee::Value(_) => {}
        }
        radix_mir_core::visit::walk_callee(self, callee);
    }

    /// Retain alternate-exit call/return forms, but refuse the device thread-return marker.
    /// Walking examines operands and destinations without following CFG successors.
    fn visit_terminator(&mut self, terminator: &MirTerminator) {
        match &terminator.kind {
            MirTerminatorKind::TryCall { .. }
            | MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::Return(_)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Branch { .. }
            | MirTerminatorKind::Switch { .. }
            | MirTerminatorKind::Unreachable => {}
        }
        radix_mir_core::visit::walk_terminator(self, terminator);
    }
}

/// Collect decoded literal conversation routes in first-occurrence storage order.
///
/// Scans every function/block, including unreachable code, in program/function/block/statement
/// vector order. Only `SermoOpen` calls with exactly one constant string operand contribute;
/// computed routes and other operand forms are skipped.
/// The interner must be the one owning those string symbols. Duplicate decoded strings collapse,
/// and an empty vector means no matching literal opens were found, not that no route can open.
///
/// This supplies route facts for target qualification; it does not itself check whether a native
/// leaf implements a route or whether execution will open it. No runtime calls or I/O occur.
///
/// # Panics
///
/// An out-of-range string symbol panics in interner lookup; the supplied interner must match MIR.
#[must_use]
pub fn sermo_opened_routes(validated: &ValidatedMir<'_>, interner: &Interner) -> Vec<String> {
    sermo_opened_routes_in(validated, interner, None)
}

/// [`sermo_opened_routes`] restricted to the functions in `reachable`, or the whole program for
/// `None`. A test case is gated on the routes its own body can open, not on its unit's others.
///
/// # Panics
///
/// As [`sermo_opened_routes`].
#[must_use]
pub fn sermo_opened_routes_in(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    reachable: Option<&FxHashSet<MirFunctionId>>,
) -> Vec<String> {
    use radix_mir_core::{MirConstant, MirOperand, MirStatementKind};

    let mut routes: Vec<String> = Vec::new();
    let mut seen: FxHashSet<String> = FxHashSet::default();
    for function in &validated.program().functions {
        if reachable.is_some_and(|set| !set.contains(&function.id)) {
            continue;
        }
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                if !matches!(call.intrinsic, MirIntrinsic::ChannelOpen) {
                    continue;
                }
                let [MirOperand::Constant(MirConstant::String(symbol))] = call.args.as_slice()
                else {
                    continue;
                };
                let route =
                    radix_lexer::string_literal::decode_textus_literal(interner.resolve(*symbol));
                if seen.insert(route.clone()) {
                    routes.push(route);
                }
            }
        }
    }
    routes
}

/// Render a provider's stable route identity for a decline: `package:module::name` or
/// `kernel:<module>:module::name`, with multi-segment modules joined by `::`.
/// Mirrors the runner's host identity so a refusal names the exact host delegation
/// it refuses. All symbols must belong to `interner`.
fn provider_route(provider: &MirProvider, interner: &Interner) -> String {
    let mut segments = provider
        .module
        .iter()
        .map(|symbol| interner.resolve(*symbol).to_owned())
        .collect::<Vec<_>>();
    segments.push(interner.resolve(provider.name).to_owned());
    let route = segments.join("::");
    match provider.kind {
        MirProviderKind::Package => format!("package:{route}"),
        MirProviderKind::Kernel(module) => format!("kernel:{}:{route}", module.name()),
    }
}

/// Classify all functions in validated MIR using its coherent type and callable-signature facts.
///
/// Includes unused library functions, unlike [`classify_clif_reachable`]. Returns `Capable`
/// if no known gap is found, otherwise `Rejected` with a nonempty vector of gap occurrences
/// in visitor order. Does not emit, mutate the token or prove that later lowering will succeed.
#[must_use]
pub fn classify_clif_lowerability(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
) -> Lowerability {
    ClifCapability::new(
        validated.validation().types.as_table(),
        &validated.validation().functions,
        Some(interner),
        None,
        false,
    )
    .classify_program(validated.program())
}

/// Classify functions discovered from `entry` by the static reachability collector.
///
/// `entry` is a program-scoped function ID, normally selected by `MirNames`. `None` visits no
/// function bodies and returns `Capable`; an unknown ID likewise has no body to inspect and
/// is not diagnosed here. The lowering separately checks that a selected entry exists.
/// `device` admits bridge-backed device shapes and skips dispatch-target bodies; `None`
/// keeps the device-free policy refusals.
///
/// Edges include direct function/definition calls, constant function operands, host lane bodies
/// and cursor-stream producers. Definition lookup keeps the last stored function for each source `DefId`; it
/// does not follow every specialization with that source. Indirect value flow and closure
/// body IDs are not followed by this collector.
/// Within each discovered function all blocks are visited, even unreachable ones. Uses the
/// token's matching types/signatures and returns gaps in visitor order, not call-discovery order.
/// Acceptance is only a pre-pass verdict; lowering can still find a named refusal.
#[must_use]
pub fn classify_clif_reachable(
    validated: &ValidatedMir<'_>,
    entry: Option<MirFunctionId>,
    interner: &Interner,
    device: Option<&DeviceRoute>,
) -> Lowerability {
    classify_clif_reachable_for_output(validated, entry, interner, device, false)
}

/// Classify every function statically reachable from any entry in `entries`.
#[must_use]
pub fn classify_clif_reachable_entries(
    validated: &ValidatedMir<'_>,
    entries: &[MirFunctionId],
    interner: &Interner,
    device: Option<&DeviceRoute>,
) -> Lowerability {
    let program = validated.program();
    let mut classifier = ClifCapability::new(
        validated.validation().types.as_table(),
        &validated.validation().functions,
        Some(interner),
        device,
        false,
    );
    classifier.reachable = Some(reachable_from_entries_with_device(program, entries, device));
    classifier.classify_program(program)
}

/// Object artifacts link the host runtime archive instead of the JIT embedder bridge, so
/// embedder-only capabilities (such as custom edge callbacks) remain refused here.
pub(crate) fn classify_clif_reachable_for_object(
    validated: &ValidatedMir<'_>,
    entry: Option<MirFunctionId>,
    interner: &Interner,
    device: Option<&DeviceRoute>,
) -> Lowerability {
    classify_clif_reachable_for_output(validated, entry, interner, device, true)
}

fn classify_clif_reachable_for_output(
    validated: &ValidatedMir<'_>,
    entry: Option<MirFunctionId>,
    interner: &Interner,
    device: Option<&DeviceRoute>,
    object_runtime: bool,
) -> Lowerability {
    let program = validated.program();
    let mut classifier = ClifCapability::new(
        validated.validation().types.as_table(),
        &validated.validation().functions,
        Some(interner),
        device,
        object_runtime,
    );
    classifier.reachable = Some(reachable_from_with_device(program, entry, device));
    classifier.classify_program(program)
}

/// Classify every function with caller-supplied types and no callable-signature metadata.
///
/// Intended for fixtures that already satisfy MIR invariants and use IDs from `types`.
/// An empty signature map prevents the optional-parameter declaration check; it does not
/// establish that parameters are non-optional. No MIR validation or emission is performed.
/// A `Capable` result only means this reduced-fact walk found no gap; `Rejected` retains
/// every recorded occurrence in visitor order.
///
/// # Panics
///
/// Out-of-range type IDs panic in type-table lookup. Alias/reference chains traversed by
/// this classifier must terminate; this entry does not check that precondition.
#[must_use]
pub fn classify_with_types(program: &MirProgram, types: &TypeTable) -> Lowerability {
    ClifCapability::new(types, &FxHashMap::default(), None, None, false).classify_program(program)
}

/// Classify a fixture program with caller-supplied types and an embedder device route.
///
/// This is the device-bridge companion to [`classify_with_types`], for fixtures that pin
/// tensor construction, collection operations and other bridge-backed shapes. The route's
/// dispatch targets are empty unless the fixture explicitly models dispatched functions.
#[must_use]
pub fn classify_with_types_and_device(
    program: &MirProgram,
    types: &TypeTable,
    device: &DeviceRoute,
) -> Lowerability {
    ClifCapability::new(types, &FxHashMap::default(), None, Some(device), false)
        .classify_program(program)
}

#[cfg(test)]
pub(crate) fn classify_with_types_and_device_for_object(
    program: &MirProgram,
    types: &TypeTable,
    device: &DeviceRoute,
) -> Lowerability {
    ClifCapability::new(types, &FxHashMap::default(), None, Some(device), true)
        .classify_program(program)
}

/// Classify every function with caller-supplied types and the interner owning the program's
/// symbols, so provider-call gaps name their route identity.
///
/// Fixture companion to [`classify_with_types`] for programs whose provider declines must be
/// identifiable by route. The same fixture limits apply: no callable-signature metadata, so the
/// optional-parameter declaration check does not run, and no MIR validation or emission occurs.
/// Every provider symbol must belong to `interner`.
///
/// # Panics
///
/// Out-of-range type IDs panic in type-table lookup and out-of-range provider symbols panic in
/// interner lookup. Alias/reference chains traversed by this classifier must terminate; this
/// entry does not check that precondition.
#[must_use]
pub fn classify_with_interner(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
) -> Lowerability {
    ClifCapability::new(types, &FxHashMap::default(), Some(interner), None, false)
        .classify_program(program)
}

#[cfg(test)]
mod generator_materialization_tests {
    use super::*;
    use radix_lexer::Span;

    fn generator(
        return_ty: MirType,
        terminator: MirTerminatorKind,
        statements: Vec<radix_mir_core::MirStatement>,
        error_ty: Option<MirType>,
    ) -> MirFunction {
        MirFunction {
            id: MirFunctionId(0),
            source: Some(DefId(0)),
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![radix_mir_core::MirBlock {
                id: radix_mir_core::MirBlockId(0),
                statements,
                terminator: radix_mir_core::MirTerminator {
                    kind: terminator,
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty,
            error_ty,
            is_async: false,
            is_generator: true,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }
    }

    #[test]
    fn materialization_rejects_unconditional_loops_failable_and_effectful_generators() {
        let types = TypeTable::new();
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let finite = generator(number, MirTerminatorKind::Return(None), Vec::new(), None);
        assert!(generator_can_be_materialized(&finite));

        let infinite = generator(
            number,
            MirTerminatorKind::Branch {
                condition: MirOperand::Constant(MirConstant::Bool(true)),
                then_block: radix_mir_core::MirBlockId(0),
                else_block: radix_mir_core::MirBlockId(0),
            },
            Vec::new(),
            None,
        );
        assert!(!generator_can_be_materialized(&infinite));

        let failable = generator(
            number,
            MirTerminatorKind::Return(None),
            Vec::new(),
            Some(number),
        );
        assert!(!generator_can_be_materialized(&failable));

        let effectful = generator(
            number,
            MirTerminatorKind::Return(None),
            vec![radix_mir_core::MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: radix_mir_core::MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Constant(MirConstant::String(
                        radix_lexer::Symbol(0),
                    ))],
                },
                span: Span::default(),
            }],
            None,
        );
        assert!(!generator_can_be_materialized(&effectful));
    }
}
