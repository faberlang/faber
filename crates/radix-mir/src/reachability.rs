//! Read-only artifact reachability over linked MIR function identities.
//!
//! Callers supply the resolved roots: executable entries, selected test entries, or retained
//! library exports. Visibility and test selection live outside MIR. The result does not drive
//! emission. Every stored block is scanned, including unreachable control flow; indirect value
//! calls are not resolved. Definition references retain every specialization sharing a source.
//!
//! Package library pruning also seeds from package-wide HIR and follows templates, prelaunch
//! metadata and carried-range steps. CLIF's host walk selects one specialization, omits closure
//! bodies and may stop at device dispatches. LIR pruning additionally follows resolved channel
//! handlers. Supply those side-table edges as roots until they are represented in this query;
//! this query alone is not a safe replacement for any of those emission traversals.

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::nodes::*;
use crate::visit::{self, MirVisitor};

/// Why a function is retained. Roots take precedence over discovered edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// An executable entry, selected test, or retained export, supplied by the caller.
    Root,
    /// A statically named reference in this predecessor's body.
    Reference(MirFunctionId),
}

/// Deterministic breadth-first closure. Roots and edges are sorted by numeric function ID;
/// the first shortest predecessor wins. Missing IDs remain in the result as unresolved leaves.
#[must_use]
pub fn reachable(program: &MirProgram, roots: &[MirFunctionId]) -> BTreeMap<MirFunctionId, Reason> {
    let mut functions = BTreeMap::new();
    let mut sources = HashMap::<_, Vec<MirFunctionId>>::new();
    for function in &program.functions {
        functions.insert(function.id, function);
        if let Some(source) = function.source {
            sources.entry(source).or_default().push(function.id);
        }
    }
    let mut roots = roots.to_vec();
    roots.sort_unstable();
    roots.dedup();
    let mut reasons = BTreeMap::new();
    let mut queue = VecDeque::new();
    for root in roots {
        reasons.insert(root, Reason::Root);
        queue.push_back(root);
    }
    while let Some(id) = queue.pop_front() {
        let Some(function) = functions.get(&id) else {
            continue;
        };
        let mut collector = Edges {
            sources: &sources,
            found: Vec::new(),
        };
        collector.visit_function(function);
        collector.found.sort_unstable();
        collector.found.dedup();
        for target in collector.found {
            if let std::collections::btree_map::Entry::Vacant(entry) = reasons.entry(target) {
                entry.insert(Reason::Reference(id));
                queue.push_back(target);
            }
        }
    }
    reasons
}

struct Edges<'a> {
    sources: &'a HashMap<radix_hir::DefId, Vec<MirFunctionId>>,
    found: Vec<MirFunctionId>,
}
impl MirVisitor for Edges<'_> {
    fn visit_callee(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Function(id) => self.found.push(*id),
            MirCallee::Definition { source, .. } => {
                if let Some(ids) = self.sources.get(source) {
                    self.found.extend(ids);
                }
            }
            MirCallee::Closure(closure) => self.found.push(closure.function),
            MirCallee::Value(_) => {}
        }
        visit::walk_callee(self, callee);
    }
    fn visit_value(&mut self, value: &MirValue) {
        if let MirValueKind::Closure(closure) = &value.kind {
            self.found.push(closure.function);
        }
        visit::walk_value(self, value);
    }
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Constant(MirConstant::Function(id)) = operand {
            self.found.push(*id);
        }
        visit::walk_operand(self, operand);
    }
    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        match &call.intrinsic {
            MirIntrinsic::HostLaneLaunch(launch) => self.found.push(launch.body),
            MirIntrinsic::CursorStream(stream) => {
                if let Some(ids) = self.sources.get(&stream.callee) {
                    self.found.extend(ids);
                }
            }
            MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                remap, transform, ..
            }) => {
                self.found.push(*remap);
                self.found.extend(*transform);
            }
            _ => {}
        }
        visit::walk_runtime_call(self, call);
    }
}
