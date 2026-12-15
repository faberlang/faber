//! Strongly connected components of caller-selected declared-type dependencies.
//!
//! Callers supply `DefId` roots and directed adjacency lists from one coherent definition
//! namespace; this module returns a node-to-component map without interpreting field types.
//! Edges determine reachability, including successors not listed among the roots. Missing
//! adjacency entries are leaves. Semantic closing analysis uses the partition to identify
//! cyclic owners; deciding which dependencies count and which cycles need warnings is external.
//!
//! Every reached node belongs to exactly one component. A singleton is cyclic only if it has
//! a self-edge, which callers must inspect separately. This is an allocating, recursive graph
//! query: no diagnostics, I/O, or shared-state mutation, and no depth-limit recovery.

use crate::DefId;
use handroll::{FxHashMap, FxHashSet};

/// Partition all nodes reachable from `nodes` into maximal mutually reachable components.
///
/// An edge `a → b` means that `a` depends on `b`. Isolated roots are included, unreachable
/// edge-map keys are ignored, and successors outside `nodes` are followed rather than rejected.
/// Filter edges before calling if `nodes` must be the complete output domain. Duplicate edges
/// and self-edges are accepted; an empty root set returns an empty map.
///
/// Component numbers are dense, zero-based, local to this result, and assigned as components
/// finish. They are not persistent definition identities or a cycle flag. Roots are visited
/// by ascending `DefId`; adjacency vector order still affects discovery and numbering, and
/// hash-map iteration order is not an ordering contract. Callers should compare membership,
/// and test singleton self-edges separately when detecting cycles.
///
/// The Tarjan traversal takes linear graph work after sorting the roots and uses storage
/// proportional to reached nodes plus a cloned successor list for each active recursive call.
/// There is no recursion-depth guard; very deep graphs can exhaust the thread stack.
#[must_use]
// The hasher is deliberately fixed to Fx: callers and the result use Fx
// collections throughout, so generalizing over `BuildHasher` adds nothing.
#[allow(clippy::implicit_hasher)]
pub fn strongly_connected_components(
    nodes: &FxHashSet<DefId>,
    edges: &FxHashMap<DefId, Vec<DefId>>,
) -> FxHashMap<DefId, usize> {
    /// Per-query Tarjan state; discovered indices never change, while low links track
    /// the earliest active vertex reachable from each unfinished subtree.
    struct Tarjan<'e> {
        edges: &'e FxHashMap<DefId, Vec<DefId>>,
        // Discovery order distinguishes unseen nodes from already completed components.
        index: FxHashMap<DefId, usize>,
        low: FxHashMap<DefId, usize>,
        // Only unfinished vertices stay here; completed components must not lower low links.
        stack: Vec<DefId>,
        on_stack: FxHashSet<DefId>,
        component: FxHashMap<DefId, usize>,
        next_index: usize,
        next_component: usize,
    }
    impl Tarjan<'_> {
        /// Discover an unseen node, then pop a component when its root's low link closes.
        fn visit(&mut self, node: DefId) {
            self.index.insert(node, self.next_index);
            self.low.insert(node, self.next_index);
            self.next_index += 1;
            self.stack.push(node);
            self.on_stack.insert(node);
            // Owning the list releases the borrow of `edges` before recursive mutation of self.
            let successors = self.edges.get(&node).cloned().unwrap_or_default();
            for next in successors {
                if !self.index.contains_key(&next) {
                    self.visit(next);
                    let low = self.low[&node].min(self.low[&next]);
                    self.low.insert(node, low);
                } else if self.on_stack.contains(&next) {
                    // An active back edge uses discovery order, not the target's low link.
                    // An edge to a completed component cannot merge that component back in.
                    let low = self.low[&node].min(self.index[&next]);
                    self.low.insert(node, low);
                }
            }
            // Equality marks the oldest active vertex in this component. Stack order makes
            // all its members a contiguous suffix, ending at the root itself.
            if self.low[&node] == self.index[&node] {
                while let Some(member) = self.stack.pop() {
                    self.on_stack.remove(&member);
                    self.component.insert(member, self.next_component);
                    if member == node {
                        break;
                    }
                }
                self.next_component += 1;
            }
        }
    }

    let mut tarjan = Tarjan {
        edges,
        index: FxHashMap::default(),
        low: FxHashMap::default(),
        stack: Vec::new(),
        on_stack: FxHashSet::default(),
        component: FxHashMap::default(),
        next_index: 0,
        next_component: 0,
    };
    // Deterministic traversal order; the partition itself is order-free.
    let mut ordered: Vec<DefId> = nodes.iter().copied().collect();
    ordered.sort_unstable_by_key(|def| def.0);
    for node in ordered {
        if !tarjan.index.contains_key(&node) {
            tarjan.visit(node);
        }
    }
    tarjan.component
}
