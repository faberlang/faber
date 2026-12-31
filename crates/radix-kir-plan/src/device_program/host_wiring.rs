//! Host call-site storage identities and call-order evidence for device-program construction.
//!
//! Given a MIR program and selected kernel IDs, collect argument and return-destination identities
//! from ordinary `Call` statements in functions with no shader stage. A slot is a kernel parameter
//! position or its return-form result; a host identity is a function ID plus a bare local/temp.
//! Kernel parameter names do not participate. A temp copied into exactly one local is canonicalized
//! to that local so lowering's call-then-bind pattern can connect producer and consumer slots.
//!
//! Projected places, constants, block-local value operands, and discarded results have no identity.
//! Any such occurrence marks its slot unknown for strict equality joins. Statically identified
//! references other than a recognized direct call's callee mark the selected kernel opaque,
//! disabling strict joins and ordering queries. Direct calls include function IDs, selected source
//! definition IDs, and constant-function callees; dynamic targets are not resolved.
//!
//! These are storage-use sets, not reaching definitions or a general alias analysis. Collection
//! visits even unreachable statements; only the call-order analysis in `loop_carry.rs` ignores
//! entry-unreachable sites. That analysis supplies reverse-postorder and reachable-after pairs,
//! retained separately for each host function. Ordered maps/sets make facts deterministic for fixed
//! MIR; an ordering witness must never combine relations from different CFGs. First-call diagnostic
//! spans use MIR vector traversal order instead of CFG order and can name an unreachable statement.
//!
//! The constructor in `constructor.rs` decides whether these facts permit buffer unification,
//! consumption classification, or removal of loop-carried scheduling edges. This collector assumes
//! coherent MIR IDs and call argument positions; it returns no diagnostics, mutates only its owned
//! analysis state, and performs no I/O. Unknown facts withhold strict joins rather than guessing.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::error::CycleHostCall;
use super::loop_carry::{CallOrder, CallSite, LinearLoop, analyze_calls};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir::visit::{MirVisitor, walk_callee, walk_operand, walk_stmt, walk_value};
use radix_mir::{
    MirCallee, MirConstant, MirFunction, MirFunctionId, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProgram, MirStatement, MirStatementKind, MirTempId, MirValue, MirValueKind,
};

/// Function-local storage key before pairing it with its owning host function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum HostBase {
    /// A host binding; repeated assignments retain this storage identity.
    Local(MirLocalId),
    /// A temporary with no unique local home found by `temp_homes`.
    Temp(MirTempId),
}

/// One host storage identity, not a particular write generation or runtime tensor allocation.
///
/// The function ID prevents identically numbered locals/temps in different functions from joining.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct HostValue {
    /// Host function owning the local/temp namespace.
    pub(super) function: MirFunctionId,
    /// Bare storage key, with uniquely homed temps canonicalized to locals.
    pub(super) base: HostBase,
}

/// Which of a kernel's bindings a call site feeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum SlotKey {
    /// The kernel's zero-based parameter position (call-site argument position), independent of
    /// the parameter's local ID. Collection saturates positions above `u32::MAX` to that value;
    /// well-formed callers must not depend on that malformed-input fallback.
    Param(u32),
    /// The kernel's return-form output (the call's `destination`).
    Result,
}

/// Selected kernel and binding key whose host storage-use set is collected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Slot {
    /// Kernel function ID in the analyzed program, not its device-program vector index.
    pub(super) kernel: MirFunctionId,
    /// Parameter argument position or return destination; not an ABI buffer binding number.
    pub(super) key: SlotKey,
}

impl Slot {
    /// Name a parameter slot by zero-based call argument position, without checking its existence.
    #[must_use]
    pub(super) fn param(kernel: MirFunctionId, position: u32) -> Self {
        Self {
            kernel,
            key: SlotKey::Param(position),
        }
    }

    /// Name the return-destination slot, even if calls discard or do not produce a result.
    #[must_use]
    pub(super) fn result(kernel: MirFunctionId) -> Self {
        Self {
            kernel,
            key: SlotKey::Result,
        }
    }

    /// Map a resource's source local to the declaring kernel's first matching parameter position.
    ///
    /// Returns `None` for a nonparameter local or a position that does not fit in `u32`. The
    /// position is in `kernel.params`, not a numeric interpretation of the local ID.
    #[must_use]
    pub(super) fn of_param_local(kernel: &MirFunction, local: MirLocalId) -> Option<Self> {
        let position = kernel
            .params
            .iter()
            .position(|param| param.local == local)?;
        Some(Self::param(kernel.id, u32::try_from(position).ok()?))
    }
}

/// Everything the host call sites say about one slot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct SlotSites {
    /// Every known storage identity seen at a call site; empty when none could be recovered.
    /// Unknown occurrences do not erase identities already recorded here.
    pub(super) values: BTreeSet<HostValue>,
    /// At least one occurrence lacked a bare storage identity; once set, later known sites cannot
    /// restore strict join eligibility. Known values remain recorded alongside this marker.
    pub(super) unknown: bool,
}

/// Owned storage-use sets and caller-scoped call-order evidence for selected kernels.
///
/// Missing rows mean no recognized direct occurrence was recorded. Opaque kernels and unknown
/// slots remain represented, but `same_host_values` refuses them. A missing order row supplies no
/// evidence, not proof that its kernels cannot execute together.
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostWiring {
    /// Parameter/result occurrences, accumulated without path or generation distinctions.
    slots: BTreeMap<Slot, SlotSites>,
    /// Selected kernels statically referenced other than as a recognized direct host callee.
    opaque: BTreeSet<MirFunctionId>,
    /// Each host CFG's reverse-postorder and reachable-after relations. Keeping the caller key
    /// prevents an RPO rank from one CFG from borrowing reachability from another.
    orders: BTreeMap<MirFunctionId, CallOrder>,
    /// The first host call of each directly called kernel in function/block/statement vector order,
    /// including unreachable statements. Used only as context for dependency-cycle diagnostics.
    first_calls: BTreeMap<MirFunctionId, FirstHostCall>,
    pub(super) loops: Vec<HostLoop>,
    reachable_calls: BTreeMap<MirFunctionId, Vec<LoopCall>>,
    temp_homes: BTreeMap<MirFunctionId, BTreeMap<MirTempId, MirLocalId>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct HostLoop {
    pub(super) caller: MirFunctionId,
    pub(super) header: radix_mir::MirBlockId,
    pub(super) calls: Vec<LoopCall>,
    /// Positions of the repeating calls; other calls are entry and exit occurrences.
    pub(super) iteration: Range<usize>,
    /// Storage touched by an operation that is not one of the modeled calls.
    pub(super) unmodeled: BTreeSet<HostValue>,
    /// Outside the iteration, a host access before the first device use or after the
    /// last one does not intervene in the traced generations.
    pub(super) boundary_uses: Vec<(usize, HostValue)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LoopCall {
    pub(super) kernel: MirFunctionId,
    pub(super) block: radix_mir::MirBlockId,
    pub(super) statement: usize,
    pub(super) single_visit: bool,
    args: Vec<Option<HostValue>>,
    result: Option<HostValue>,
    moved_from: Option<HostValue>,
}

impl LoopCall {
    pub(super) fn value(&self, key: SlotKey) -> Option<HostValue> {
        match key {
            SlotKey::Param(position) => self.args.get(position as usize).copied().flatten(),
            SlotKey::Result => self.result,
        }
    }
}

/// One recorded host call before entry-file provenance has been supplied.
///
/// `HostWiring::first_call` compares the stored host with the caller's entry-function ID; this
/// record itself carries no path and cannot establish which file owns its span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FirstHostCall {
    /// MIR function owning the selected call statement.
    pub(super) host: MirFunctionId,
    /// Body-relative byte range from that statement; no file identity is encoded.
    pub(super) span: Span,
}

impl HostWiring {
    #[doc(hidden)]
    pub fn loops_is_empty(&self) -> bool {
        self.loops.is_empty()
    }

    /// Other direct uses of the declarations shared by this trace. An opaque use has no
    /// call-site binding to preserve, so the declarations must stay in the legacy graph.
    pub(super) fn other_calls<'a>(
        &'a self,
        loop_: &HostLoop,
    ) -> Option<impl Iterator<Item = (MirFunctionId, &'a LoopCall)>> {
        let kernels: BTreeSet<_> = loop_.calls.iter().map(|call| call.kernel).collect();
        if !kernels.is_disjoint(&self.opaque) {
            return None;
        }
        let caller = loop_.caller;
        let sites: BTreeSet<_> = loop_
            .calls
            .iter()
            .map(|call| (call.block, call.statement))
            .collect();
        Some(
            self.reachable_calls
                .iter()
                .flat_map(|(&owner, calls)| calls.iter().map(move |call| (owner, call)))
                .filter(move |(owner, call)| {
                    kernels.contains(&call.kernel)
                        && (*owner != caller || !sites.contains(&(call.block, call.statement)))
                }),
        )
    }

    /// Use legacy temp homes only to detect potential sharing with an unmodeled trace,
    /// never to pick which generation a read sees within the trace.
    pub(super) fn canonical_storage(&self, value: HostValue) -> HostValue {
        if let HostBase::Temp(temp) = value.base
            && let Some(&local) = self
                .temp_homes
                .get(&value.function)
                .and_then(|homes| homes.get(&temp))
        {
            return HostValue {
                base: HostBase::Local(local),
                ..value
            };
        }
        value
    }

    pub(super) fn used_by_other_kernels(&self, loop_: &HostLoop, value: HostValue) -> bool {
        let value = self.canonical_storage(value);
        self.slots.iter().any(|(slot, sites)| {
            sites.values.contains(&value)
                && !loop_.calls.iter().any(|call| call.kernel == slot.kernel)
        })
    }

    /// The recorded sites of `slot`, including known values and any unknown marker.
    /// `None` means no direct call recorded the slot, not that an opaque reference is absent.
    #[cfg(test)]
    #[must_use]
    pub(super) fn sites(&self, slot: Slot) -> Option<&SlotSites> {
        self.slots.get(&slot)
    }

    /// Whether any statically recognized reference outside a selected direct statement callee
    /// made `kernel` opaque, including a direct `TryCall` or a function constant used as data.
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_opaque(&self, kernel: MirFunctionId) -> bool {
        self.opaque.contains(&kernel)
    }

    /// The strict known values of `slot`: `None` for an absent site, an unknown occurrence, or an
    /// opaque kernel. An empty set is retained rather than filtered.
    #[must_use]
    pub(super) fn known_values(&self, slot: Slot) -> Option<&BTreeSet<HostValue>> {
        self.known(slot).map(|sites| &sites.values)
    }

    /// The raw recorded values of `slot` and whether host evidence about it is uncertain.
    ///
    /// `None` means no direct call recorded the slot, which is outside what host evidence can
    /// check. Otherwise the values include every known occurrence even alongside an unknown one,
    /// and `uncertain` is set when any occurrence was unknown or the slot's kernel is opaque.
    #[must_use]
    pub(super) fn recorded_values(&self, slot: Slot) -> Option<(&BTreeSet<HostValue>, bool)> {
        let sites = self.slots.get(&slot)?;
        Some((
            &sites.values,
            sites.unknown || self.opaque.contains(&slot.kernel),
        ))
    }

    /// Whether two slots have equal, nonempty storage-use sets with no unknown/opaque evidence.
    ///
    /// Partial overlap is insufficient: extra call sites can require distinct buffers. This method
    /// does not forbid comparing slots of the same kernel; that exclusion is the constructor's
    /// responsibility. Equal storage sets do not themselves prove value-generation equivalence.
    #[must_use]
    pub(super) fn same_host_values(&self, a: Slot, b: Slot) -> bool {
        let (Some(a_values), Some(b_values)) = (self.known_values(a), self.known_values(b)) else {
            return false;
        };
        !a_values.is_empty() && a_values == b_values
    }

    /// Whether a known result slot shares any recorded storage with any parameter slot.
    ///
    /// Used to keep re-fed return buffers classified as consumed even when strict set equality
    /// cannot join them, such as a producer called more often than its consumer or a self-update
    /// across host iterations. Non-result, absent, unknown, and opaque result slots return `false`.
    ///
    /// Parameter slots are examined through their recorded known values even if they also carry
    /// an unknown marker or belong to an opaque kernel. Partial overlap suffices and no call-order
    /// check is made: this witnesses shared storage, not which write a later read observes.
    #[must_use]
    pub(super) fn result_value_feeds_a_param(&self, result: Slot) -> bool {
        if !matches!(result.key, SlotKey::Result) {
            return false;
        }
        let Some(sites) = self.known(result) else {
            return false;
        };
        !sites.values.is_empty()
            && self.slots.iter().any(|(slot, slot_sites)| {
                matches!(slot.key, SlotKey::Param(_))
                    && slot_sites
                        .values
                        .iter()
                        .any(|value| sites.values.contains(value))
            })
    }

    /// Whether distinct, nonopaque kernels meet the host-loop carry criterion.
    ///
    /// At least one host CFG must reach a consumer call after a producer call, and every CFG
    /// with that reachability must lack a producer-before-consumer RPO witness. A branch-only
    /// RPO comparison in an unrelated caller cannot veto a carry, but a reachable within-step
    /// producer in any caller still blocks this classification. This does not inspect buffer
    /// identities or model iteration counts.
    #[must_use]
    pub(super) fn is_loop_carried(&self, producer: MirFunctionId, consumer: MirFunctionId) -> bool {
        if !self.direct_pair(producer, consumer) {
            return false;
        }
        let pair = (producer, consumer);
        let mut witnessed = false;
        for (&host, order) in &self.orders {
            if order.reaches.contains(&pair) {
                if !self.is_loop_carried_in(host, producer, consumer) {
                    return false;
                }
                witnessed = true;
            }
        }
        witnessed
    }

    /// Whether `producer` reaches `consumer` after it in this caller, without a within-step RPO
    /// witness. This is one caller's carry evidence; `is_loop_carried` also checks every
    /// other caller that has a reachable producer-to-consumer path. A missing caller row, equal
    /// kernel IDs, or either opaque kernel returns `false`.
    #[must_use]
    pub(super) fn is_loop_carried_in(
        &self,
        host: MirFunctionId,
        producer: MirFunctionId,
        consumer: MirFunctionId,
    ) -> bool {
        if !self.direct_pair(producer, consumer) {
            return false;
        }
        self.orders.get(&host).is_some_and(|order| {
            order.reaches.contains(&(producer, consumer))
                && !order.before.contains(&(producer, consumer))
        })
    }

    /// Whether one caller's CFG supports `first` before `second` and has no opposing reachable
    /// order. RPO alone can order mutually exclusive branch sites; its reachable-after witness
    /// must come from the same host function.
    #[must_use]
    pub(super) fn is_before_unopposed_in(
        &self,
        host: MirFunctionId,
        first: MirFunctionId,
        second: MirFunctionId,
    ) -> bool {
        self.is_before_in(host, first, second) && !self.is_before_in(host, second, first)
    }

    /// Whether any single caller supports `first` before `second` without an opposing reachable
    /// order in that same caller. Facts from other callers cannot cancel this witness.
    #[must_use]
    pub(super) fn is_before_unopposed(&self, first: MirFunctionId, second: MirFunctionId) -> bool {
        self.orders
            .keys()
            .any(|&host| self.is_before_unopposed_in(host, first, second))
    }

    /// Callers that independently establish an unopposed order for this kernel pair.
    #[must_use]
    pub(super) fn unopposed_callers(
        &self,
        first: MirFunctionId,
        second: MirFunctionId,
    ) -> Vec<MirFunctionId> {
        self.orders
            .keys()
            .copied()
            .filter(|&host| self.is_before_unopposed_in(host, first, second))
            .collect()
    }

    /// Whether one caller supplies both an RPO-before pair and a reachable-after pair.
    ///
    /// Both facts must belong to `host`, but they may come from different call-site pairs of the
    /// same kernels. This is existential scheduling evidence, not dominance, a must-execute
    /// order, or a claim that the consumer reads this producer's write. Equal/opaque kernels and
    /// missing caller rows return `false`.
    #[must_use]
    pub(super) fn is_before_in(
        &self,
        host: MirFunctionId,
        first: MirFunctionId,
        second: MirFunctionId,
    ) -> bool {
        self.direct_pair(first, second)
            && self.orders.get(&host).is_some_and(|order| {
                order.before.contains(&(first, second)) && order.reaches.contains(&(first, second))
            })
    }

    /// Whether any single caller supports `first` before `second`.
    ///
    /// RPO alone can order mutually exclusive branch sites. Its reachable-after witness must
    /// come from the same host function, and both kernels must be distinct and nonopaque.
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_before(&self, first: MirFunctionId, second: MirFunctionId) -> bool {
        self.orders
            .keys()
            .any(|&host| self.is_before_in(host, first, second))
    }

    /// Exclude self-pairs and opaque references before interpreting positional-call evidence.
    /// Selection membership is implicit in the stored order rows, not checked by this predicate.
    fn direct_pair(&self, first: MirFunctionId, second: MirFunctionId) -> bool {
        first != second && !self.opaque.contains(&first) && !self.opaque.contains(&second)
    }

    /// Return the first collected direct call of `kernel`, qualified only by the supplied entry ID.
    ///
    /// First means MIR function/block/statement vector order, including unreachable blocks, not
    /// dynamic execution order. `None` means no direct host `Call` occurrence was collected.
    /// With `entry == None`, a returned call always has `in_entry_function == false`. The caller
    /// must supply the correct package entry: no source-file map is consulted here, and opacity
    /// does not suppress a previously recorded diagnostic call.
    #[must_use]
    pub(super) fn first_call(
        &self,
        kernel: MirFunctionId,
        entry: Option<MirFunctionId>,
    ) -> Option<CycleHostCall> {
        self.first_calls.get(&kernel).map(|call| CycleHostCall {
            host: call.host,
            span: call.span,
            in_entry_function: entry == Some(call.host),
        })
    }

    /// Borrow a slot only when every recorded occurrence has an identity and its kernel is
    /// nonopaque. `None` covers absence as well as either refusal; an empty set is not filtered.
    fn known(&self, slot: Slot) -> Option<&SlotSites> {
        if self.opaque.contains(&slot.kernel) {
            return None;
        }
        self.slots.get(&slot).filter(|sites| !sites.unknown)
    }

    /// Accumulate one occurrence; an unknown occurrence permanently blocks strict equality joins.
    fn record(&mut self, slot: Slot, value: Option<HostValue>) {
        let sites = self.slots.entry(slot).or_default();
        match value {
            Some(value) => {
                sites.values.insert(value);
            }
            None => sites.unknown = true,
        }
    }
}

/// Collect storage-use and ordering facts for `selected_kernels` from non-device-stage functions.
///
/// Selected source `DefId`s are resolved using the program's function metadata; if several selected
/// functions carry one source ID, the first in function-vector order wins. Call arguments must be
/// in signature order; function, block, local, and temporary identities must be coherent within
/// this program. No interner or type arena is needed. Empty selection yields empty facts.
/// A missing shader stage is the host-function filter, not a separate device-role classification.
///
/// Temp homes are recomputed for each host function before traversal. Storage-use collection scans
/// all blocks, while call-order evidence comes only from entry-reachable direct call sites. No
/// program nodes are changed and unsupported identities become unknown instead of diagnostics.
#[must_use]
#[doc(hidden)]
pub fn collect_host_wiring(
    program: &MirProgram,
    selected_kernels: &BTreeSet<MirFunctionId>,
) -> HostWiring {
    // Real lowering calls a named kernel through `MirCallee::Definition`
    // (the source `DefId`), not `MirCallee::Function`: resolve it to the
    // selected kernel whose `source` is that definition.
    let by_source = program
        .functions
        .iter()
        .filter(|function| selected_kernels.contains(&function.id))
        .filter_map(|function| function.source.map(|source| (source, function.id)))
        .collect();
    let mut collector = Collector {
        selected: selected_kernels,
        by_source,
        function: None,
        temp_homes: BTreeMap::new(),
        wiring: HostWiring::default(),
    };
    for function in program
        .functions
        .iter()
        .filter(|function| function.shader_stage.is_none())
    {
        collector.function = Some(function.id);
        collector.temp_homes = temp_homes(function);
        collector.visit_function(function);
        let sites = collector.call_sites(function);
        let analysis = analyze_calls(function, &sites);
        if !analysis.order.before.is_empty() || !analysis.order.reaches.is_empty() {
            collector.wiring.orders.insert(function.id, analysis.order);
        }
        let calls: Vec<_> = analysis
            .reachable
            .iter()
            .filter_map(|site| {
                loop_call_at(
                    function,
                    site,
                    !analysis.cyclic_blocks.contains(&site.block),
                )
            })
            .collect();
        for blocks in analysis.linear_loops {
            if let Some(loop_) = collector.loop_calls(function, blocks, &calls) {
                collector.wiring.loops.push(loop_);
            }
        }
        if !calls.is_empty() {
            collector.wiring.reachable_calls.insert(function.id, calls);
            collector
                .wiring
                .temp_homes
                .insert(function.id, std::mem::take(&mut collector.temp_homes));
        }
    }
    collector.wiring
}

/// Visitor state across host functions; local canonicalization is replaced for each caller.
struct Collector<'a> {
    /// Kernel function IDs whose direct and indirect occurrences matter to construction.
    selected: &'a BTreeSet<MirFunctionId>,
    /// Selected kernels by their source definition.
    by_source: Vec<(DefId, MirFunctionId)>,
    /// Current host function; `None` before the first function traversal.
    function: Option<MirFunctionId>,
    /// The local each temp of the function being visited is moved into by a
    /// plain operand assign (`Temp(k)` is the call destination, the local is
    /// the `let` binding). A temp moved into more than one local has no
    /// home. Canonicalizing the temp to its local's identity is what joins a
    /// call's result slot to the later call sites that read the binding —
    /// without it the lowering's temp-then-move shape would record the
    /// producer and the consumer under different identities.
    temp_homes: BTreeMap<MirTempId, MirLocalId>,
    /// Accumulated facts across all visited host functions.
    wiring: HostWiring,
}

/// The local each temp lands in, from the function's plain operand assigns:
/// `local ← Temp(k)` (the lowering's temp-then-move shape for a call whose
/// result binds to a `let`). A temp assigned into two different locals is
/// ambiguous and gets no home; a local reassigned from several temps is the
/// loop-carry shape and keeps every temp's home.
///
/// This is a function-wide syntactic mapping, not copy propagation: paths, move order, and later
/// writes are not analyzed. Projected sources/destinations and non-operand computations do not
/// establish homes. Repeated copies to the same local are unambiguous.
fn temp_homes(function: &MirFunction) -> BTreeMap<MirTempId, MirLocalId> {
    let mut homes: BTreeMap<MirTempId, MirLocalId> = BTreeMap::new();
    let mut ambiguous: BTreeSet<MirTempId> = BTreeSet::new();
    let moved_temp = |value: &MirValue| -> Option<MirTempId> {
        let MirValueKind::Operand(operand) = &value.kind else {
            return None;
        };
        match operand {
            MirOperand::Temp(temp) => Some(*temp),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Temp(temp) => Some(temp),
                MirPlaceBase::Local(_) => None,
            },
            _ => None,
        }
    };
    for data in &function.blocks {
        for statement in &data.statements {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                continue;
            };
            let Some(temp) = moved_temp(value) else {
                continue;
            };
            if place.projections.is_empty()
                && let MirPlaceBase::Local(local) = place.base
                && homes.insert(temp, local).is_some_and(|home| home != local)
            {
                ambiguous.insert(temp);
            }
        }
    }
    homes.retain(|temp, _| !ambiguous.contains(temp));
    homes
}

impl Collector<'_> {
    /// The value identity of `base` inside the host function being visited
    /// (`None` outside any function). A temp with a home carries its local's
    /// identity: the call result it holds is the binding the later call
    /// sites read.
    fn host_value(&self, base: &MirPlaceBase) -> Option<HostValue> {
        let base = match base {
            MirPlaceBase::Local(local) => HostBase::Local(*local),
            MirPlaceBase::Temp(temp) => self
                .temp_homes
                .get(temp)
                .map_or(HostBase::Temp(*temp), |local| HostBase::Local(*local)),
        };
        Some(HostValue {
            function: self.function?,
            base,
        })
    }

    /// Projected elements/fields cannot stand for an entire tensor binding, so withhold identity.
    fn place_identity(&self, place: &MirPlace) -> Option<HostValue> {
        if place.projections.is_empty() {
            self.host_value(&place.base)
        } else {
            None
        }
    }

    /// Admit only bare addressable storage; constants and block-local values lack a binding key.
    fn operand_identity(&self, operand: &MirOperand) -> Option<HostValue> {
        match operand {
            MirOperand::Place(place) => self.place_identity(place),
            MirOperand::Temp(temp) => self.host_value(&MirPlaceBase::Temp(*temp)),
            MirOperand::Value(_) | MirOperand::Constant(_) => None,
        }
    }

    /// Resolve a direct callee to the selected set; closures and dynamic function values return
    /// `None` rather than being treated as ordinary argument-position calls.
    fn selected_direct(&self, callee: &MirCallee) -> Option<MirFunctionId> {
        let id = match callee {
            MirCallee::Function(id)
            | MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => *id,
            MirCallee::Definition { source, .. } => self.kernel_of_definition(*source)?,
            _ => return None,
        };
        self.selected.contains(&id).then_some(id)
    }

    /// Find the first selected kernel with this source definition; `None` means no selected match.
    fn kernel_of_definition(&self, source: DefId) -> Option<MirFunctionId> {
        self.by_source
            .iter()
            .find_map(|&(def, id)| (def == source).then_some(id))
    }

    /// The direct call sites of selected kernels in `function`, by block and
    /// statement position.
    fn call_sites(&self, function: &MirFunction) -> Vec<CallSite> {
        let mut sites = Vec::new();
        for (block, data) in function.blocks.iter().enumerate() {
            for (statement, stmt) in data.statements.iter().enumerate() {
                let MirStatementKind::Call { callee, .. } = &stmt.kind else {
                    continue;
                };
                if let Some(kernel) = self.selected_direct(callee) {
                    sites.push(CallSite {
                        kernel,
                        block,
                        statement,
                    });
                }
            }
        }
        sites
    }

    fn loop_calls(
        &self,
        function: &MirFunction,
        blocks: LinearLoop,
        sites: &[LoopCall],
    ) -> Option<HostLoop> {
        let iteration_blocks: BTreeSet<_> = blocks
            .iteration
            .iter()
            .map(|&block| function.blocks[block].id)
            .collect();
        let kernels: BTreeSet<_> = sites
            .iter()
            .filter(|site| iteration_blocks.contains(&site.block))
            .map(|site| site.kernel)
            .collect();
        let mut calls = Vec::new();
        let mut iteration = 0..0;
        let mut unmodeled = BTreeSet::new();
        let mut boundary_uses = Vec::new();
        let raw_value = |base: &MirPlaceBase| raw_host_value(function.id, base);
        let header = function.blocks[blocks.iteration[0]].id;
        for (block, repeating) in blocks
            .before
            .into_iter()
            .map(|block| (block, false))
            .chain(blocks.iteration.into_iter().map(|block| (block, true)))
            .chain(blocks.after.into_iter().map(|block| (block, false)))
        {
            let body = &function.blocks[block];
            if body.id == header {
                iteration.start = calls.len();
            }
            if repeating
                && matches!(
                    body.terminator.kind,
                    radix_mir::MirTerminatorKind::TryCall { .. }
                )
            {
                return None;
            }
            let mut sites = sites
                .iter()
                .filter(|site| site.block == body.id && kernels.contains(&site.kernel))
                .peekable();
            let mut coalesced_move = None;
            for (statement, stmt) in body.statements.iter().enumerate() {
                if let Some(call) = sites.next_if(|site| site.statement == statement) {
                    if let Some(from) = call.moved_from {
                        coalesced_move = Some(statement + 1);
                        unmodeled.insert(from);
                    }
                    calls.push(call.clone());
                    continue;
                }
                if coalesced_move == Some(statement) {
                    continue;
                }
                // Host clobbers are not represented in the device-only generation trace.
                let mut touch = |value| {
                    if repeating {
                        unmodeled.insert(value);
                    } else {
                        boundary_uses.push((calls.len(), value));
                    }
                };
                if let Some(place) = radix_mir::read_analysis::statement_destination_place(stmt) {
                    touch(raw_value(&place.base));
                }
                if matches!(
                    stmt.kind,
                    MirStatementKind::Call { .. } | MirStatementKind::RuntimeCall { .. }
                ) {
                    radix_mir::read_analysis::statement_read_slots(stmt)
                        .iter()
                        .map(raw_value)
                        .for_each(touch);
                }
            }
            if repeating {
                iteration.end = calls.len();
            } else if let radix_mir::MirTerminatorKind::TryCall {
                destination,
                error_place,
                ..
            } = &body.terminator.kind
            {
                boundary_uses.extend(
                    radix_mir::read_analysis::terminator_read_slots(&body.terminator.kind)
                        .iter()
                        .map(raw_value)
                        .chain(
                            destination
                                .iter()
                                .chain([error_place])
                                .map(|place| raw_value(&place.base)),
                        )
                        .map(|value| (calls.len(), value)),
                );
            }
        }
        Some(HostLoop {
            caller: function.id,
            header,
            calls,
            iteration,
            unmodeled,
            boundary_uses,
        })
    }

    /// Disable strict joins/order for a selected kernel with an indirect reference; ignore others.
    fn mark_opaque(&mut self, id: MirFunctionId) {
        if self.selected.contains(&id) {
            self.wiring.opaque.insert(id);
        }
    }
}

fn raw_host_value(function: MirFunctionId, base: &MirPlaceBase) -> HostValue {
    HostValue {
        function,
        base: match base {
            MirPlaceBase::Local(local) => HostBase::Local(*local),
            MirPlaceBase::Temp(temp) => HostBase::Temp(*temp),
        },
    }
}

fn loop_call_at(function: &MirFunction, site: &CallSite, single_visit: bool) -> Option<LoopCall> {
    let block = &function.blocks[site.block];
    let MirStatementKind::Call {
        destination, args, ..
    } = &block.statements[site.statement].kind
    else {
        return None;
    };
    let raw_value = |base: &MirPlaceBase| raw_host_value(function.id, base);
    let place_value =
        |place: &MirPlace| place.projections.is_empty().then(|| raw_value(&place.base));
    let operand_value = |operand: &MirOperand| match operand {
        MirOperand::Place(place) => place_value(place),
        MirOperand::Temp(temp) => Some(raw_value(&MirPlaceBase::Temp(*temp))),
        _ => None,
    };
    let mut result = destination.as_ref().and_then(place_value);
    let mut moved_from = None;
    // Coalesce only the immediate call-temp-to-local move, not a delayed assignment
    // that could follow a read of the old local. The original temp is not a modeled binding.
    if let Some(
        from @ HostValue {
            base: HostBase::Temp(_),
            ..
        },
    ) = result
        && let Some(MirStatementKind::Assign { place, value }) = block
            .statements
            .get(site.statement + 1)
            .map(|next| &next.kind)
        && let Some(
            to @ HostValue {
                base: HostBase::Local(_),
                ..
            },
        ) = place_value(place)
        && matches!(&value.kind, MirValueKind::Operand(operand) if operand_value(operand) == Some(from))
    {
        result = Some(to);
        moved_from = Some(from);
    }
    Some(LoopCall {
        kernel: site.kernel,
        block: block.id,
        statement: site.statement,
        single_visit,
        args: args.iter().map(operand_value).collect(),
        result,
        moved_from,
    })
}

impl MirVisitor for Collector<'_> {
    /// Record positional storage identities without walking the selected callee as an escape.
    /// Arguments are still visited because passing another kernel as data makes that kernel
    /// opaque. Nonselected calls use the normal walker, as do terminators via `visit_callee`.
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        let MirStatementKind::Call {
            destination,
            callee,
            args,
        } = &stmt.kind
        else {
            walk_stmt(self, stmt);
            return;
        };
        let Some(kernel) = self.selected_direct(callee) else {
            walk_stmt(self, stmt);
            return;
        };
        // Do not use call-order reachability to choose diagnostic context: the witness needs a
        // deterministic syntactic location even when no executable path to this statement exists.
        if let Some(host) = self.function {
            self.wiring
                .first_calls
                .entry(kernel)
                .or_insert(FirstHostCall {
                    host,
                    span: stmt.span,
                });
        }
        for (position, arg) in args.iter().enumerate() {
            // Well-formed signatures fit the position key; oversized input collapses to the
            // maximum key instead of panicking here. This visitor is not an arity validator.
            let slot = Slot::param(kernel, u32::try_from(position).unwrap_or(u32::MAX));
            let identity = self.operand_identity(arg);
            self.wiring.record(slot, identity);
            // A kernel passed as an argument value is reached indirectly.
            self.visit_operand(arg);
        }
        let identity = destination
            .as_ref()
            .and_then(|place| self.place_identity(place));
        self.wiring.record(Slot::result(kernel), identity);
    }

    /// Reached only for callees of calls that are not a direct host `Call` of
    /// a selected kernel (those return early in `visit_stmt`): a failable
    /// `TryCall`, a closure call, or a function value.
    fn visit_callee(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Function(id)
            | MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => {
                self.mark_opaque(*id);
            }
            MirCallee::Definition { source, .. } => {
                if let Some(id) = self.kernel_of_definition(*source) {
                    self.mark_opaque(id);
                }
            }
            MirCallee::Closure(closure) => self.mark_opaque(closure.function),
            MirCallee::Value(_) => {}
        }
        walk_callee(self, callee);
    }

    // A closure's function identity can escape before any call; treating that reference as opaque
    // avoids equating its captures/calling convention with positional host tensor arguments.
    fn visit_value(&mut self, value: &MirValue) {
        if let MirValueKind::Closure(closure) = &value.kind {
            self.mark_opaque(closure.function);
        }
        walk_value(self, value);
    }

    // A selected function used as data is conservatively opaque, even without a witnessed call.
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Constant(MirConstant::Function(id)) = operand {
            self.mark_opaque(*id);
        }
        walk_operand(self, operand);
    }
}

#[cfg(test)]
#[path = "host_wiring_test.rs"]
mod tests;
