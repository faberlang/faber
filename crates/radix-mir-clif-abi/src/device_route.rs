//! Device-dispatch routing table and MIR call-graph reachability shared across
//! `radix-mir-clif-kernel`, `radix-mir-clif-lower`, `radix-mir-clif`, and `faber-device-runtime`.

use handroll::{FxHashMap, FxHashSet};
use radix_mir_core::visit::MirVisitor;
use radix_mir_core::{
    MirCallee, MirConstant, MirFunctionId, MirIntrinsic, MirOperand, MirProgram, MirRuntimeCall,
};
use radix_types::DefId;

/// Device-dispatch plan attached to a Cranelift host compilation.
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
