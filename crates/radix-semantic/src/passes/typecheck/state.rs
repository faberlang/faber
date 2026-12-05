//! Pure scoped state machines and checker-local context frames for HIR typechecking.
//!
//! `TypeChecker` delegates per-body posture, normal/error exit channels, interval
//! admission, lexical binding scopes, assertion-refinement undo stacks, function-scope
//! generic metadata, shape-obligation boundary tracking, store/access handoffs, and
//! pass configuration to the explicit state types in this module.
//!
//! Every transition here is pure (no HIR traversal, no diagnostics, no I/O, no FFI)
//! and obeys three structural invariants:
//! - Illegal mode combinations are unrepresentable by construction: `BodyPosture`
//!   prevents a module entry from becoming a device/kernel/AIR/generator/`reddet`
//!   context and prevents `nucleum_entry` outside a device body; `CallableSuspension`
//!   prevents `reddet` without `exspecta` or inside a generator; `ReturnChannel`
//!   prevents an explicit return annotation from accumulating an inferred return;
//!   `ErrorSink::Trap` owns its `error_flowed` flag so trap flow cannot leak outside
//!   an active `capta` boundary; `IntervallumMode` prevents unbounded `±∞` admission
//!   without direct-step admission.
//! - Inherit-vs-reset policies at nested boundaries (`BodyFrame::nested`,
//!   `BodyPosture::nested`) are explicit and exhaustive rather than using
//!   `..Default::default()`.
//! - `ScopeStack` keeps its O(1) `shadow` cache coherent with the innermost lexical
//!   scope entry across push, pop, insert, refinement override, snapshot restore,
//!   and owning-scope rewrites, while `AssertRefinementStack` keeps binding-type
//!   and interval/equal-length undo records in a single synchronized stack.
//! - `FlowEdgeState`, `FlowEdgeFrame`, and `join_binding_fact` carry one
//!   control-flow edge's binding facts, restore a branch-entry frame
//!   atomically, and decide the per-binding normal-edge join; store kills
//!   dominate narrowing, and every transition is total.
//!
//! Bounded BFS model checks in `state_proof_test.rs` verify these coupled state
//! machines across their full transition alphabets.

use crate::locale::LocalePack;
use crate::types::InferVar;
use crate::{IndexId, TypeId};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirId, HirTypeParam};
use radix_lexer::{Span, Symbol};
use radix_syntax::{GenericParamKind, NumericParamKind};
use radix_target::Target;
use radix_types::ContractRef;
use std::hash::Hash;
use std::sync::Arc;

use super::{BindingInfo, flow_range, store};

/// Async and generator suspension posture of a callable body.
///
/// Couples `exspecta` (`await`), `reddet` (`await` + return), and `cede` (`yield`)
/// permissions so impossible combinations (`reddet` without `exspecta`, or `reddet`
/// inside a generator) are unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CallableSuspension {
    /// Ordinary synchronous body: no `exspecta`, `reddet`, or `cede`.
    Sync,
    /// Async non-generator function: `exspecta` and `reddet` allowed, no `cede`.
    AsyncFunction,
    /// Synchronous cursor generator: `cede` allowed, no `exspecta` or `reddet`.
    SyncGenerator,
    /// Async cursor generator: `exspecta` and `cede` allowed, no `reddet`.
    AsyncGenerator,
}

impl CallableSuspension {
    /// Construct the exact suspension posture from declaration `is_async` and `is_generator` flags.
    #[must_use]
    pub(crate) const fn from_flags(is_async: bool, is_generator: bool) -> Self {
        match (is_async, is_generator) {
            (false, false) => Self::Sync,
            (true, false) => Self::AsyncFunction,
            (false, true) => Self::SyncGenerator,
            (true, true) => Self::AsyncGenerator,
        }
    }

    /// Whether `cede` (`yield`) is permitted in this body.
    #[must_use]
    pub(crate) const fn is_generator(self) -> bool {
        match self {
            Self::Sync | Self::AsyncFunction => false,
            Self::SyncGenerator | Self::AsyncGenerator => true,
        }
    }

    /// Whether `exspecta` (`await`) is permitted in this body.
    #[must_use]
    pub(crate) const fn allows_await(self) -> bool {
        match self {
            Self::Sync | Self::SyncGenerator => false,
            Self::AsyncFunction | Self::AsyncGenerator => true,
        }
    }

    /// Whether `reddet` (await-and-return) is permitted in this body.
    #[must_use]
    pub(crate) const fn allows_await_return(self) -> bool {
        match self {
            Self::AsyncFunction => true,
            Self::Sync | Self::SyncGenerator | Self::AsyncGenerator => false,
        }
    }
}

/// Execution domain and suspension posture of the active body.
///
/// Couples main-entry, host/device, AIR-lane, kernel-entry, and suspension
/// capabilities so illegal combinations are unrepresentable:
/// - `MainEntry` can never be a device/kernel/AIR body, generator, or `reddet` context.
/// - `nucleum_entry` can only exist inside a `Device` body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BodyPosture {
    /// Module entry block (`incipit` or top-level statements).
    /// Entry permits unhandled failable calls and awaits (when `is_async`); helpers
    /// and closures drop back to `Host` via [`Self::nested`].
    MainEntry { is_async: bool },
    /// Ordinary host function, closure, or `praefixum` block.
    Host {
        air_lane: bool,
        suspension: CallableSuspension,
    },
    /// Systems device entry (`@ nucleum`) or device helper body.
    Device {
        nucleum_entry: bool,
        air_lane: bool,
        suspension: CallableSuspension,
    },
}

impl BodyPosture {
    /// Default synchronous host posture outside any declaration body.
    #[must_use]
    pub(crate) const fn default_host() -> Self {
        Self::Host {
            air_lane: false,
            suspension: CallableSuspension::Sync,
        }
    }

    /// Posture for a module entry block.
    #[must_use]
    pub(crate) const fn for_main_entry(is_async: bool) -> Self {
        Self::MainEntry { is_async }
    }

    /// Posture for a declared function or method body.
    #[must_use]
    pub(crate) const fn for_function(
        is_kernel: bool,
        air_lane: bool,
        suspension: CallableSuspension,
    ) -> Self {
        if is_kernel {
            Self::Device {
                nucleum_entry: true,
                air_lane,
                suspension,
            }
        } else {
            Self::Host {
                air_lane,
                suspension,
            }
        }
    }

    /// Posture for a nested body (closure or `praefixum` block).
    ///
    /// Explicit inherit-vs-reset contract:
    /// - Inherits: device execution domain, `nucleum_entry`, and `air_lane`.
    /// - Resets: `MainEntry` becomes `Host { air_lane: false }`; suspension always
    ///   resets to [`CallableSuspension::Sync`].
    #[must_use]
    pub(crate) const fn nested(self) -> Self {
        match self {
            Self::MainEntry { .. } => Self::Host {
                air_lane: false,
                suspension: CallableSuspension::Sync,
            },
            Self::Host { air_lane, .. } => Self::Host {
                air_lane,
                suspension: CallableSuspension::Sync,
            },
            Self::Device {
                nucleum_entry,
                air_lane,
                ..
            } => Self::Device {
                nucleum_entry,
                air_lane,
                suspension: CallableSuspension::Sync,
            },
        }
    }

    /// Whether the active frame is the module entry block itself.
    #[must_use]
    pub(crate) const fn in_main_frame(self) -> bool {
        match self {
            Self::MainEntry { .. } => true,
            Self::Host { .. } | Self::Device { .. } => false,
        }
    }

    /// Whether the active body is a systems device entry or helper.
    #[must_use]
    pub(crate) const fn is_device_function(self) -> bool {
        match self {
            Self::Device { .. } => true,
            Self::MainEntry { .. } | Self::Host { .. } => false,
        }
    }

    /// Whether the active body is an `@ radix lane "air"` function.
    #[must_use]
    pub(crate) const fn is_air_function(self) -> bool {
        match self {
            Self::MainEntry { .. } => false,
            Self::Host { air_lane, .. } | Self::Device { air_lane, .. } => air_lane,
        }
    }

    /// Whether the active body is an `@ nucleum` device-entry kernel.
    #[must_use]
    pub(crate) const fn is_nucleum_entry(self) -> bool {
        match self {
            Self::Device { nucleum_entry, .. } => nucleum_entry,
            Self::MainEntry { .. } | Self::Host { .. } => false,
        }
    }

    /// Whether the active body is a cursor generator.
    #[must_use]
    pub(crate) const fn is_generator(self) -> bool {
        match self {
            Self::MainEntry { .. } => false,
            Self::Host { suspension, .. } | Self::Device { suspension, .. } => {
                suspension.is_generator()
            }
        }
    }

    /// Whether the active body may consume `promissum` values with await forms.
    #[must_use]
    pub(crate) const fn allows_await(self) -> bool {
        match self {
            Self::MainEntry { is_async } => is_async,
            Self::Host { suspension, .. } | Self::Device { suspension, .. } => {
                suspension.allows_await()
            }
        }
    }

    /// Whether the active body may use `reddet` to await and return.
    #[must_use]
    pub(crate) const fn allows_await_return(self) -> bool {
        match self {
            Self::MainEntry { .. } => false,
            Self::Host { suspension, .. } | Self::Device { suspension, .. } => {
                suspension.allows_await_return()
            }
        }
    }
}

/// Active normal-return contract for `redde` and `cede` statements.
///
/// Replaces the coupled `(current_return, inferred_return, allow_inferred_return)`
/// triple so an explicit return annotation can never accumulate an inferred return
/// and a disallowed context can never hold a synthesized return type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ReturnChannel<T = TypeId> {
    /// Return statements are disallowed (e.g., omitted return annotation on a named function or entry).
    Disallowed,
    /// Explicit expected return type; `redde` checks against `T` and never synthesizes.
    Expected(T),
    /// Synthesize the normal return type from `redde` statements.
    Infer(Option<T>),
}

impl<T: Copy> ReturnChannel<T> {
    /// Expected return type when an explicit contract is active.
    #[must_use]
    pub(crate) const fn expected(self) -> Option<T> {
        match self {
            Self::Expected(ty) => Some(ty),
            Self::Disallowed | Self::Infer(_) => None,
        }
    }

    /// Whether a `redde` statement is permitted in this channel.
    #[must_use]
    pub(crate) const fn allows_return(self) -> bool {
        match self {
            Self::Disallowed => false,
            Self::Expected(_) | Self::Infer(_) => true,
        }
    }

    /// Record a synthesized return type in [`Self::Infer`].
    ///
    /// Returns `None` when seeding the first inferred return (or when not in
    /// `Infer` mode), or `Some(existing)` when a prior inferred return must be
    /// joined against `ty`.
    pub(crate) fn record_inferred(&mut self, ty: T) -> Option<T> {
        match self {
            Self::Infer(slot @ None) => {
                *slot = Some(ty);
                None
            }
            Self::Infer(Some(existing)) => Some(*existing),
            Self::Disallowed | Self::Expected(_) => None,
        }
    }

    /// Take the synthesized return type on exit from an inferred-return body.
    pub(crate) fn take_inferred(&mut self) -> Option<T> {
        match self {
            Self::Infer(slot) => slot.take(),
            Self::Disallowed | Self::Expected(_) => None,
        }
    }
}

/// Current alternate-exit context for `iace` and handled failable calls.
///
/// Coupling `error_flowed` inside [`Self::Trap`] makes it impossible for
/// trap-flow state to exist outside an active `capta` boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ErrorSink<T = TypeId, V = InferVar> {
    /// Function-level alternate-exit type declared on the current function.
    Function(T),
    /// Local handler type introduced by `fac/cape` or handled blocks.
    Local(T),
    /// Union hole collecting escaping error types inside `capta { ... }`.
    ///
    /// The hole supplies only the error parameter of the tagged `trapped` result;
    /// `error_flowed` distinguishes "the T slot received error types" from
    /// "nothing inside the boundary can fail" (`trap_error_channel_empty`).
    Trap { hole: V, error_flowed: bool },
}

/// Complete per-body checking context swapped atomically at every body boundary
/// (functions, `praefixum` blocks, closures, and module entry) so no mode flag
/// or channel can leak across nested bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BodyFrame<T = TypeId, V = InferVar> {
    pub(crate) posture: BodyPosture,
    pub(crate) return_channel: ReturnChannel<T>,
    pub(crate) error_sink: Option<ErrorSink<T, V>>,
}

impl<T: Copy, V: Copy + PartialEq> BodyFrame<T, V> {
    /// Root synchronous host frame before entering any item or entry body.
    #[must_use]
    pub(crate) const fn root_host() -> Self {
        Self {
            posture: BodyPosture::default_host(),
            return_channel: ReturnChannel::Disallowed,
            error_sink: None,
        }
    }

    /// Frame for a module entry block (`incipit` or top-level statements).
    #[must_use]
    pub(crate) const fn for_main_entry(is_async: bool) -> Self {
        Self {
            posture: BodyPosture::for_main_entry(is_async),
            return_channel: ReturnChannel::Disallowed,
            error_sink: None,
        }
    }

    /// Frame for a named function or method body.
    #[must_use]
    pub(crate) fn for_function(
        is_kernel: bool,
        air_lane: bool,
        suspension: CallableSuspension,
        ret_ty: Option<T>,
        err_ty: Option<T>,
    ) -> Self {
        Self {
            posture: BodyPosture::for_function(is_kernel, air_lane, suspension),
            return_channel: match ret_ty {
                Some(ty) => ReturnChannel::Expected(ty),
                None => ReturnChannel::Disallowed,
            },
            error_sink: err_ty.map(ErrorSink::Function),
        }
    }

    /// Frame for a nested body (closure or `praefixum` block) with explicit
    /// return and error channels.
    ///
    /// Inherits device, kernel-entry, and AIR-lane posture via
    /// [`BodyPosture::nested`]; resets main-entry and suspension permissions.
    #[must_use]
    pub(crate) const fn nested(
        self,
        return_channel: ReturnChannel<T>,
        error_sink: Option<ErrorSink<T, V>>,
    ) -> Self {
        Self {
            posture: self.posture.nested(),
            return_channel,
            error_sink,
        }
    }

    /// Swap this frame with `other` in place for atomic entry/exit at body boundaries.
    pub(crate) fn swap_with(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
    }

    /// Enter a fresh inferred-return channel, returning the previous channel for restoration.
    pub(crate) fn enter_inferred_return(&mut self) -> ReturnChannel<T> {
        std::mem::replace(&mut self.return_channel, ReturnChannel::Infer(None))
    }

    /// Exit an inferred-return channel, restoring `previous` and returning any synthesized type.
    pub(crate) fn exit_inferred_return(&mut self, previous: ReturnChannel<T>) -> Option<T> {
        let inferred = self.return_channel.take_inferred();
        self.return_channel = previous;
        inferred
    }

    /// Install a temporary alternate-exit sink, returning the previous sink for restoration.
    pub(crate) fn enter_error_sink(
        &mut self,
        sink: Option<ErrorSink<T, V>>,
    ) -> Option<ErrorSink<T, V>> {
        std::mem::replace(&mut self.error_sink, sink)
    }

    /// Restore an alternate-exit sink saved by [`Self::enter_error_sink`].
    pub(crate) fn restore_error_sink(&mut self, previous: Option<ErrorSink<T, V>>) {
        self.error_sink = previous;
    }

    /// Enter a `capta` trap boundary, returning the previous error sink to restore on exit.
    pub(crate) fn enter_trap(&mut self, hole: V) -> Option<ErrorSink<T, V>> {
        self.error_sink.replace(ErrorSink::Trap {
            hole,
            error_flowed: false,
        })
    }

    /// Exit a `capta` trap boundary, restoring `previous` and returning whether
    /// any error flowed into the exited trap sink.
    pub(crate) fn exit_trap(&mut self, previous: Option<ErrorSink<T, V>>) -> bool {
        let exited = std::mem::replace(&mut self.error_sink, previous);
        match exited {
            Some(ErrorSink::Trap { error_flowed, .. }) => error_flowed,
            Some(ErrorSink::Function(_) | ErrorSink::Local(_)) | None => false,
        }
    }

    /// Mark alternate-exit flow toward the active `capta` trap hole.
    ///
    /// Returns `true` when `hole` matches the currently active `ErrorSink::Trap`.
    pub(crate) fn mark_trap_flow(&mut self, hole: V) -> bool {
        match &mut self.error_sink {
            Some(ErrorSink::Trap {
                hole: active,
                error_flowed,
            }) if *active == hole => {
                *error_flowed = true;
                true
            }
            Some(ErrorSink::Trap { .. } | ErrorSink::Function(_) | ErrorSink::Local(_)) | None => {
                false
            }
        }
    }
}

/// Admission posture for interval expressions (`a ‥ b [per step]`).
///
/// Couples dynamic `per` step admission with root unbounded `±∞` loop-head
/// admission so an unbounded loop head without direct-step admission is
/// unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum IntervallumMode {
    /// Stored interval value: neither dynamic `per` steps nor unbounded `±∞` endpoints admitted.
    Stored,
    /// Direct consumer (range loop head or slice window): dynamic `per` step admitted; bounded endpoints only.
    DirectStep,
    /// Direct host `itera` range loop head: both dynamic `per` step and root `±∞` endpoint admitted.
    DirectUnboundedLoopHead,
}

impl IntervallumMode {
    /// Whether the current interval expression may carry a dynamic `per` step.
    #[must_use]
    pub(crate) const fn allows_direct_step(self) -> bool {
        match self {
            Self::Stored => false,
            Self::DirectStep | Self::DirectUnboundedLoopHead => true,
        }
    }

    /// Whether the current root interval expression may use an unbounded `±∞` endpoint.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn allows_unbounded(self) -> bool {
        match self {
            Self::Stored | Self::DirectStep => false,
            Self::DirectUnboundedLoopHead => true,
        }
    }

    /// Enable direct-step admission while preserving any active root unbounded admission.
    /// Returns the previous mode for exact restoration.
    pub(crate) fn enter_direct_step(&mut self) -> Self {
        let next = match *self {
            Self::Stored | Self::DirectStep => Self::DirectStep,
            Self::DirectUnboundedLoopHead => Self::DirectUnboundedLoopHead,
        };
        std::mem::replace(self, next)
    }

    /// Enable both direct-step and root unbounded `±∞` admission for a direct `itera` loop head.
    /// Returns the previous mode for exact restoration.
    pub(crate) fn enter_unbounded_loop_head(&mut self) -> Self {
        std::mem::replace(self, Self::DirectUnboundedLoopHead)
    }

    /// Consume root unbounded `±∞` admission so nested intervals inside `start`,
    /// `end`, or `step` are checked as ordinary bounded intervals while preserving
    /// direct-step admission.
    pub(crate) fn consume_root_unbounded(&mut self) -> bool {
        match *self {
            Self::DirectUnboundedLoopHead => {
                *self = Self::DirectStep;
                true
            }
            Self::Stored | Self::DirectStep => false,
        }
    }

    /// Restore a mode previously returned by [`Self::enter_direct_step`] or
    /// [`Self::enter_unbounded_loop_head`].
    pub(crate) fn restore(&mut self, previous: Self) {
        *self = previous;
    }
}

/// Lexical binding scope stack paired with an O(1) nearest-binding shadow index.
///
/// Keeping both representations behind one state type enforces shadow coherence:
/// every insert, scope pop, refinement override, snapshot restore, and owning-scope
/// rewrite updates both maps together.
#[derive(Debug, Clone)]
pub(crate) struct ScopeStack<D = DefId, B = BindingInfo> {
    scopes: Vec<FxHashMap<D, B>>,
    shadow: FxHashMap<D, B>,
}

impl<D, B> Default for ScopeStack<D, B> {
    fn default() -> Self {
        Self {
            scopes: Vec::new(),
            shadow: FxHashMap::default(),
        }
    }
}

impl<D: Copy + Eq + Hash, B: Copy> ScopeStack<D, B> {
    /// Open a new empty lexical scope.
    pub(crate) fn push_scope(&mut self) {
        self.scopes.push(FxHashMap::default());
    }

    /// Close the innermost lexical scope and restore shadowed outer bindings in `shadow`.
    /// No-op when no scope is active.
    pub(crate) fn pop_scope(&mut self) {
        let Some(popped) = self.scopes.pop() else {
            return;
        };
        for def_id in popped.keys() {
            let outer = self
                .scopes
                .iter()
                .rev()
                .find_map(|scope| scope.get(def_id).copied());
            match outer {
                Some(info) => {
                    self.shadow.insert(*def_id, info);
                }
                None => {
                    self.shadow.remove(def_id);
                }
            }
        }
    }

    /// Insert a binding into the innermost active scope and update the shadow index.
    /// No-op when no lexical scope is open.
    pub(crate) fn insert(&mut self, def_id: D, info: B) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(def_id, info);
            self.shadow.insert(def_id, info);
        }
    }

    /// Look up the nearest visible binding in O(1).
    #[must_use]
    pub(crate) fn lookup(&self, def_id: &D) -> Option<B> {
        self.shadow.get(def_id).copied()
    }

    /// Look up a binding specifically in the innermost active scope (without consulting outer scopes).
    #[must_use]
    pub(crate) fn lookup_in_innermost(&self, def_id: &D) -> Option<B> {
        self.scopes
            .last()
            .and_then(|scope| scope.get(def_id).copied())
    }

    /// Read-only view of the nearest-binding shadow map.
    #[must_use]
    pub(crate) fn shadow(&self) -> &FxHashMap<D, B> {
        &self.shadow
    }

    /// Install a binding fact in the innermost active scope (if any) and the shadow map.
    pub(crate) fn set_current(&mut self, def_id: D, info: B) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(def_id, info);
        }
        self.shadow.insert(def_id, info);
    }

    /// Temporarily refine a visible binding in the innermost scope and shadow map,
    /// returning its previous value (or `None` without mutation if absent).
    pub(crate) fn override_visible(&mut self, def_id: D, refine: impl FnOnce(B) -> B) -> Option<B> {
        let original = self.lookup(&def_id)?;
        let refined = refine(original);
        self.set_current(def_id, refined);
        Some(original)
    }

    /// Rewrite every lexical scope currently owning `def_id` together with the shadow map.
    pub(crate) fn rewrite_owning_scopes(&mut self, def_id: D, info: B) {
        for scope in &mut self.scopes {
            if scope.contains_key(&def_id) {
                scope.insert(def_id, info);
            }
        }
        self.shadow.insert(def_id, info);
    }

    /// Restore a saved flow snapshot into the shadow map and each binding's nearest owning scope.
    pub(crate) fn restore_snapshot(&mut self, bindings: &FxHashMap<D, B>) {
        self.shadow.clone_from(bindings);
        for (&def_id, &info) in bindings {
            if let Some(scope) = self
                .scopes
                .iter_mut()
                .rev()
                .find(|scope| scope.contains_key(&def_id))
            {
                scope.insert(def_id, info);
            }
        }
    }

    /// Number of currently open lexical scopes.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn depth(&self) -> usize {
        self.scopes.len()
    }

    /// Read-only slice of open lexical scopes (outermost first) for proof verification.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn raw_scopes(&self) -> &[FxHashMap<D, B>] {
        &self.scopes
    }
}

/// One block's synchronized assertion-refinement undo frame: binding-type
/// overrides paired with interval, equal-length, and equal-count undo records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AssertRefinementFrame<
    D = DefId,
    B = BindingInfo,
    R = flow_range::RangeUndo,
    P = ((DefId, u32), (DefId, u32)),
    C = (
        crate::tensor_type_directed::CountTerm,
        crate::tensor_type_directed::CountTerm,
    ),
> {
    pub(super) bindings: Vec<(D, Option<B>)>,
    pub(super) ranges: Vec<(D, R)>,
    pub(super) equal_lengths: Vec<P>,
    pub(super) equal_counts: Vec<C>,
}

impl<D, B, R, P, C> Default for AssertRefinementFrame<D, B, R, P, C> {
    fn default() -> Self {
        Self {
            bindings: Vec::new(),
            ranges: Vec::new(),
            equal_lengths: Vec::new(),
            equal_counts: Vec::new(),
        }
    }
}

/// Synchronized stack of per-block assertion-refinement undo frames.
///
/// Replaces the parallel `assert_refinements` and `assert_range_undos` stacks so
/// pushing and popping binding and interval undos is always atomic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AssertRefinementStack<
    D = DefId,
    B = BindingInfo,
    R = flow_range::RangeUndo,
    P = ((DefId, u32), (DefId, u32)),
    C = (
        crate::tensor_type_directed::CountTerm,
        crate::tensor_type_directed::CountTerm,
    ),
> {
    frames: Vec<AssertRefinementFrame<D, B, R, P, C>>,
}

impl<D, B, R, P, C> Default for AssertRefinementStack<D, B, R, P, C> {
    fn default() -> Self {
        Self { frames: Vec::new() }
    }
}

impl<D: Copy + Eq, B: Copy, R, P, C> AssertRefinementStack<D, B, R, P, C> {
    /// Open an empty synchronized assertion undo frame for a block.
    pub(crate) fn push_frame(&mut self) {
        self.frames.push(AssertRefinementFrame::default());
    }

    /// Pop the innermost synchronized assertion undo frame, or `None` when no frame is open.
    pub(crate) fn pop_frame(&mut self) -> Option<AssertRefinementFrame<D, B, R, P, C>> {
        self.frames.pop()
    }

    /// Whether no assertion frame is currently open.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Record a binding-type undo entry in the innermost open frame.
    pub(crate) fn record_binding_undo(&mut self, def_id: D, saved: Option<B>) {
        if let Some(frame) = self.frames.last_mut() {
            frame.bindings.push((def_id, saved));
        }
    }

    /// Record an interval undo entry in the innermost open frame.
    pub(crate) fn record_range_undo(&mut self, def_id: D, undo: R) {
        if let Some(frame) = self.frames.last_mut() {
            frame.ranges.push((def_id, undo));
        }
    }

    /// Record an equal-length assumption undo entry in the innermost open frame.
    pub(crate) fn record_equal_length_undo(&mut self, pair: P) {
        if let Some(frame) = self.frames.last_mut() {
            frame.equal_lengths.push(pair);
        }
    }

    /// Record an equal-count assumption undo entry in the innermost open frame.
    ///
    /// Count terms name immutable size parameters, so stores never invalidate
    /// these records; they unwind only with their frame.
    pub(crate) fn record_equal_counts_undo(&mut self, pair: C) {
        if let Some(frame) = self.frames.last_mut() {
            frame.equal_counts.push(pair);
        }
    }

    /// Find the most recent nonempty saved binding override for `def_id` across open frames.
    #[must_use]
    pub(crate) fn saved_binding(&self, def_id: D) -> Option<B> {
        self.frames
            .iter()
            .rev()
            .flat_map(|frame| frame.bindings.iter().rev())
            .find_map(|(saved_def, saved)| (*saved_def == def_id).then_some(*saved).flatten())
    }

    /// Drop binding-type undo records for `def_id` across all open frames after assignment invalidation.
    pub(crate) fn invalidate_binding(&mut self, def_id: D) {
        for frame in &mut self.frames {
            frame.bindings.retain(|(saved_def, _)| *saved_def != def_id);
        }
    }

    /// Drop equal-length undo records referencing `def_id` across all open frames.
    pub(crate) fn retain_equal_lengths(&mut self, mut keep: impl FnMut(&P) -> bool) {
        for frame in &mut self.frames {
            frame.equal_lengths.retain(&mut keep);
        }
    }

    /// Number of currently open assertion frames.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn depth(&self) -> usize {
        self.frames.len()
    }
}

/// One control-flow edge's visible binding state with its assignment marks.
///
/// The edge observation that branch checking captures and the normal-edge flow
/// join consumes. Pure data: the checker driver fills it from the scope stack
/// and the range engine, and every transition is a total, side-effect-free
/// update. The binding half joins through [`join_binding_fact`]; the interval
/// half joins by hull through the range engine.
#[derive(Debug, Clone, Default)]
pub(super) struct FlowEdgeState<D = DefId, B = BindingInfo, R = flow_range::RangeSnapshot> {
    /// The visible binding state a read on this edge would see: declared
    /// types, plus any refinement this edge proves.
    pub(super) bindings: FxHashMap<D, B>,
    /// Bindings syntactically assigned on this edge, including nested stores.
    /// Captures start empty; the branch checker adds its store inventory
    /// before the join. The join resets these IDs to the recorded base
    /// instead of retaining a fact that may predate the store.
    pub(super) invalidated: FxHashSet<D>,
    /// Integer interval facts and mutation versions at this edge. Joined by
    /// interval hull, independently of the type facts in `bindings`.
    pub(super) ranges: R,
}

impl<D: Copy + Eq + Hash, B: Copy, R> FlowEdgeState<D, B, R> {
    /// Capture one edge observation from the visible bindings and intervals.
    /// Assignment marks start empty: the branch checker adds its store
    /// inventory after the body is checked.
    pub(super) fn capture(bindings: FxHashMap<D, B>, ranges: R) -> Self {
        Self {
            bindings,
            invalidated: FxHashSet::default(),
            ranges,
        }
    }

    /// Mark every listed binding as assigned on this edge.
    pub(super) fn mark_all_invalidated(&mut self, def_ids: impl IntoIterator<Item = D>) {
        self.invalidated.extend(def_ids);
    }

    /// Replace the edge's interval facts, e.g. after the branch condition ran
    /// and its calls killed interval knowledge.
    pub(super) fn set_ranges(&mut self, ranges: R) {
        self.ranges = ranges;
    }
}

/// Captured entry state of one branch edge, restored atomically on scope exit.
///
/// A branch body or guarded-loop body runs inside this frame. The pop rewrites
/// the shadow map, every binding's nearest owning lexical scope, and the
/// interval engine to the captured edge in one step, so no early exit or
/// nested mutation can leave half of the entry state behind. Assignment marks
/// are deliberately not captured: they belong to the edge result, not to
/// entry restoration.
#[derive(Debug, Clone)]
pub(super) struct FlowEdgeFrame<D = DefId, B = BindingInfo, R = flow_range::RangeSnapshot> {
    bindings: FxHashMap<D, B>,
    ranges: R,
}

impl<D: Copy + Eq + Hash, B: Copy, R: Clone> FlowEdgeFrame<D, B, R> {
    /// Capture the entry state to restore after the branch body.
    pub(super) fn capture(bindings: FxHashMap<D, B>, ranges: R) -> Self {
        Self { bindings, ranges }
    }

    /// Replace the captured intervals, e.g. after loop-entry kills ran
    /// between the capture and the body.
    pub(super) fn set_ranges(&mut self, ranges: R) {
        self.ranges = ranges;
    }

    /// Restore the captured bindings into the scope stack: the shadow map and
    /// each binding's nearest owning scope, so a later scope exit cannot
    /// resurrect a pre-edge type.
    pub(super) fn restore_scopes(&self, scopes: &mut ScopeStack<D, B>) {
        scopes.restore_snapshot(&self.bindings);
    }

    /// Borrow the captured intervals for the range engine's restore.
    pub(super) fn ranges(&self) -> &R {
        &self.ranges
    }

    /// Read-only view of the captured bindings for proof verification.
    #[cfg(test)]
    #[must_use]
    pub(super) fn captured_bindings(&self) -> &FxHashMap<D, B> {
        &self.bindings
    }
}

/// One continuing edge's per-binding join input, prepared by the driver.
///
/// Member sets are expanded by the driver in edge order (expansion may intern
/// types), so this kernel itself never touches the type arena.
#[derive(Debug, Clone, Default)]
pub(super) struct JoinEdgeFact<B = BindingInfo, M = TypeId> {
    /// The edge's visible fact for the binding; `None` when the edge lost it.
    pub(super) fact: Option<B>,
    /// The fact type's expanded member set; empty when `fact` is `None`.
    pub(super) members: Vec<M>,
}

/// Per-binding outcome of a flow join over two or more continuing edges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum BindingJoinOutcome<B = BindingInfo, M = TypeId> {
    /// Keep the incoming fact unchanged: the candidate edge lost the binding,
    /// an edge kept the incoming type, or the member intersection and the
    /// agreement check both declined.
    Keep,
    /// A store invalidated the fact on some edge; restore the recorded base.
    ResetBase(B),
    /// A store invalidated the fact and no base is recorded; the incoming
    /// fact stays, so the driver leaves the joined map untouched.
    ResetIncoming,
    /// Exactly one member survives the cross-edge intersection; the first
    /// edge's fact is re-typed to it.
    Narrow(B, M),
    /// Every continuing edge after the first carries a fact whose type equals
    /// the first edge's; retain the first edge's fact (an empty expansion is
    /// kept, not replaced by the original type).
    Agree(B),
}

/// Decide one binding's outcome in a flow join of two or more continuing edges.
///
/// Pure policy core of the checker's normal-edge flow join; the interval half
/// joins by hull in the range engine. `edges` holds every continuing edge in
/// caller order, and the first entry is the candidate edge whose fact a
/// `Narrow` or `Agree` outcome retains. `fact_ty_eq` is the checker's
/// alias-transparent fact-type equality; `member_eq` compares expanded
/// members with the same predicate. Nothing is mutated, no types are
/// interned, and no diagnostics are produced, so `state_proof_test.rs`
/// model-checks the decision over bounded inputs.
///
/// Proved laws (bounded enumeration in `state_proof_test.rs`):
/// - kill dominance: `any_assigned` forces a reset outcome regardless of the
///   member sets;
/// - idempotence: joining the joined fact with the same edges reproduces it;
/// - commutativity: permuting the edges keeps the outcome when every edge
///   fact for the binding carries the same non-type payload;
/// - soundness: a selected member lies in every edge's member set, an agreed
///   fact equals every later edge's fact, and — given the producer invariant
///   that edge facts refine the incoming fact — every outcome fact refines
///   the incoming fact;
/// - monotonicity up to the conservative retreat: shrinking edge member sets
///   can only shrink the outcome fact or fall back to `Keep`/reset.
pub(super) fn join_binding_fact<B: Copy, M: Clone>(
    incoming: B,
    edges: &[JoinEdgeFact<B, M>],
    base: Option<B>,
    any_assigned: bool,
    fact_ty_eq: impl Fn(&B, &B) -> bool,
    member_eq: impl Fn(&M, &M) -> bool,
) -> BindingJoinOutcome<B, M> {
    // A binding the candidate edge lost keeps the incoming fact; assignment
    // marks on later edges cannot resurrect it.
    let Some(candidate) = edges.first().and_then(|edge| edge.fact) else {
        return BindingJoinOutcome::Keep;
    };
    // Kill invalidation dominates: a store may re-point the binding, so no
    // refinement survives it. The recorded base replaces the fact; without
    // one, the incoming fact stays.
    if any_assigned {
        return match base {
            Some(base) => BindingJoinOutcome::ResetBase(base),
            None => BindingJoinOutcome::ResetIncoming,
        };
    }
    // Narrowing is considered only when every continuing edge re-typed the
    // binding away from its incoming type. An edge that lost the binding
    // fails this gate and keeps the incoming fact.
    let all_changed = edges
        .iter()
        .all(|edge| edge.fact.is_some_and(|fact| !fact_ty_eq(&incoming, &fact)));
    if !all_changed {
        return BindingJoinOutcome::Keep;
    }
    // Intersect the edge member sets in edge order. Past the gate every edge
    // carries a fact, so the sets here are complete.
    let mut common = edges[0].members.clone();
    for edge in &edges[1..] {
        common.retain(|member| edge.members.iter().any(|other| member_eq(member, other)));
    }
    match common.as_slice() {
        // One member survives: select it on the candidate edge's fact.
        [member] => BindingJoinOutcome::Narrow(candidate, member.clone()),
        // Identical edge types are retained even when their expansion is
        // empty; no new intersection type is constructed.
        _ if edges[1..]
            .iter()
            .all(|edge| edge.fact.is_some_and(|fact| fact_ty_eq(&candidate, &fact))) =>
        {
            BindingJoinOutcome::Agree(candidate)
        }
        // Disagreeing edges keep the incoming type.
        _ => BindingJoinOutcome::Keep,
    }
}

/// Resolve one continuing edge's binding map for the flow join.
///
/// A single normal edge supplies its own state; only bindings it assigned fall
/// back to the recorded base, since a refined fact may predate the store.
/// Kill invalidation law proved in `state_proof_test.rs`: every assigned
/// binding with a recorded base ends at that base, and nothing else changes.
pub(super) fn join_single_edge_bindings<D: Copy + Eq + Hash, B: Copy>(
    bindings: FxHashMap<D, B>,
    invalidated: &FxHashSet<D>,
    base_of: impl Fn(&D) -> Option<B>,
) -> FxHashMap<D, B> {
    let mut joined = bindings;
    for def_id in invalidated {
        if let Some(base) = base_of(def_id) {
            joined.insert(*def_id, base);
        }
    }
    joined
}

/// Checkpoint captured on entry to a `call ⊥ default` body for nested dead-default accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CallDefaultCheckpoint {
    checked_before: u32,
    proven_before: u32,
}

/// Failable-call and proven-in-bounds counters for dead `⊥` call-default tracking.
///
/// Nested call defaults consume their own proven calls on exit so an inner proven
/// default cannot make an enclosing default with an unproven sibling appear dead.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FailableCallTracker<S = Span> {
    pub(crate) checked: u32,
    pub(crate) proven: u32,
    pub(crate) dead_defaults: Vec<S>,
}

impl<S> FailableCallTracker<S> {
    /// Record that one failable call (or conversion) was checked.
    pub(crate) fn record_failable_call(&mut self) {
        self.checked += 1;
    }

    /// Record that one checked failable call was proven in range by interval facts.
    pub(crate) fn record_proven_call(&mut self) {
        self.proven += 1;
    }

    /// Capture counts before checking a `call ⊥ default` body.
    #[must_use]
    pub(crate) const fn begin_call_default(&self) -> CallDefaultCheckpoint {
        CallDefaultCheckpoint {
            checked_before: self.checked,
            proven_before: self.proven,
        }
    }

    /// Close a `call ⊥ default` body, consuming its proven-call delta and recording
    /// `default_span` when every failable call checked inside it was proven.
    ///
    /// Returns `true` when the default was recorded as dead (unreachable).
    pub(crate) fn finish_call_default(
        &mut self,
        checkpoint: CallDefaultCheckpoint,
        default_span: S,
    ) -> bool {
        let failable_delta = self.checked - checkpoint.checked_before;
        let proven_delta = self.proven - checkpoint.proven_before;
        // Nested defaults consume their own proven calls so they do not make an
        // enclosing default look dead.
        self.proven -= proven_delta;
        if failable_delta > 0 && failable_delta == proven_delta {
            self.dead_defaults.push(default_span);
            true
        } else {
            false
        }
    }
}

/// Bijective mapping of the active function's `magnitudo` (`size`) generic parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SizeParamContext {
    defs: FxHashSet<DefId>,
    by_name: FxHashMap<Symbol, DefId>,
}

impl SizeParamContext {
    /// Build from a function's declared type parameters, keeping only `Magnitudo` entries.
    #[must_use]
    pub(crate) fn from_type_params(type_params: &[HirTypeParam]) -> Self {
        let mut ctx = Self::default();
        for param in type_params {
            if matches!(param.kind, GenericParamKind::Size) {
                ctx.insert(param.name, param.def_id);
            }
        }
        ctx
    }

    /// Insert one `size` generic parameter into both views together.
    pub(crate) fn insert(&mut self, name: Symbol, def_id: DefId) {
        if let Some(previous) = self.by_name.insert(name, def_id) {
            self.defs.remove(&previous);
        }
        self.defs.insert(def_id);
    }

    /// Whether `def_id` is a `magnitudo` generic parameter of the active function.
    #[must_use]
    pub(crate) fn contains_def(&self, def_id: DefId) -> bool {
        self.defs.contains(&def_id)
    }

    /// Resolve a `magnitudo` generic parameter definition by source name.
    #[must_use]
    pub(crate) fn def_for_name(&self, name: Symbol) -> Option<DefId> {
        self.by_name.get(&name).copied()
    }

    /// Resolve the source name of a `magnitudo` generic parameter definition.
    #[must_use]
    pub(crate) fn name_for_def(&self, def_id: DefId) -> Option<Symbol> {
        self.by_name
            .iter()
            .find_map(|(&name, &def)| (def == def_id).then_some(name))
    }

    /// Read-only access to the active `size` parameter definition set.
    #[must_use]
    pub(crate) fn defs(&self) -> &FxHashSet<DefId> {
        &self.defs
    }
}

/// Active generic parameter kinds, enclosing genus parameters, and numeric families.
#[derive(Debug, Clone, Default)]
pub(crate) struct GenericParamContext {
    pub(crate) kinds: FxHashMap<Symbol, GenericParamKind>,
    pub(crate) genus_param_kinds: FxHashMap<Symbol, GenericParamKind>,
    pub(crate) policy_domains: FxHashMap<Symbol, radix_types::PolicyDomain>,
    pub(crate) numeric_params: FxHashMap<Symbol, NumericParamKind>,
    /// HIR type parameter identities and their own constraints, including unconstrained parameters.
    pub(crate) width_params: FxHashMap<DefId, (Symbol, Option<NumericParamKind>)>,
}

impl GenericParamContext {
    /// Resolve the generic parameter kind of `sym` across the active function and its
    /// enclosing genus, with function-local parameters shadowing enclosing ones.
    #[must_use]
    pub(crate) fn enclosing_kind(&self, sym: Symbol) -> Option<GenericParamKind> {
        self.kinds
            .get(&sym)
            .or_else(|| self.genus_param_kinds.get(&sym))
            .copied()
    }
}

/// Active `implet` bounds of generic parameters on the current function body.
#[derive(Debug, Clone, Default)]
pub(crate) struct GenericBoundsContext {
    pub(crate) bounds: FxHashMap<Symbol, Vec<ContractRef>>,
}

/// Runtime carrier axes witnessing generic size symbols for the active function and calls.
#[derive(Debug, Clone, Default)]
pub(crate) struct ShapeParamSources {
    pub(crate) sources: FxHashMap<Symbol, IndexId>,
    pub(crate) call_sources: FxHashMap<Symbol, IndexId>,
}

/// Declaration-level context swapped atomically when entering/exiting a function body.
#[derive(Debug, Clone, Default)]
pub(crate) struct FunctionScopeFrame {
    pub(crate) def_id: Option<DefId>,
    pub(crate) generics: GenericParamContext,
    pub(crate) size_params: SizeParamContext,
    pub(crate) generic_bounds: GenericBoundsContext,
    pub(crate) shape_sources: ShapeParamSources,
}

impl FunctionScopeFrame {
    /// Swap this function scope with `other` in place for atomic entry/exit.
    pub(crate) fn swap_with(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
    }

    /// Install enclosing genus numeric type parameters, returning the previous map.
    pub(crate) fn enter_numeric_params(
        &mut self,
        next: FxHashMap<Symbol, NumericParamKind>,
    ) -> FxHashMap<Symbol, NumericParamKind> {
        std::mem::replace(&mut self.generics.numeric_params, next)
    }

    /// Install the HIR type parameter row for an enclosing genus.
    pub(crate) fn enter_width_params(
        &mut self,
        next: FxHashMap<DefId, (Symbol, Option<NumericParamKind>)>,
    ) -> FxHashMap<DefId, (Symbol, Option<NumericParamKind>)> {
        std::mem::replace(&mut self.generics.width_params, next)
    }

    /// Restore numeric type parameters saved by [`Self::enter_numeric_params`].
    pub(crate) fn restore_numeric_params(&mut self, previous: FxHashMap<Symbol, NumericParamKind>) {
        self.generics.numeric_params = previous;
    }
}

/// Active shape-obligation boundary, encoding argument-over-return precedence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShapeBoundaryKind<H = HirId> {
    /// Neither a call argument nor a return expression is active.
    None,
    /// Checking a call argument (takes precedence over an enclosing `return foo(arg)`).
    Argument(u32),
    /// Checking a return expression directly outside any nested call argument.
    ReturnExpr(H),
}

/// Active call, argument, return-expression, field-path, and list-element boundary
/// for runtime shape-obligation recording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShapeSiteState<H = HirId, S = Symbol> {
    pub(crate) call: Option<H>,
    pub(crate) return_expr: Option<H>,
    pub(crate) argument: Option<u32>,
    pub(crate) fields: Vec<S>,
    pub(crate) element: bool,
}

impl<H, S> Default for ShapeSiteState<H, S> {
    fn default() -> Self {
        Self {
            call: None,
            return_expr: None,
            argument: None,
            fields: Vec::new(),
            element: false,
        }
    }
}

impl<H: Copy, S> ShapeSiteState<H, S> {
    /// Classify the active boundary, giving call arguments precedence over enclosing returns.
    #[must_use]
    pub(crate) const fn active_boundary(&self) -> ShapeBoundaryKind<H> {
        if let Some(arg) = self.argument {
            ShapeBoundaryKind::Argument(arg)
        } else if let Some(expr) = self.return_expr {
            ShapeBoundaryKind::ReturnExpr(expr)
        } else {
            ShapeBoundaryKind::None
        }
    }

    /// Install a call-site identity and return the previous one for restoration.
    pub(crate) fn enter_call(&mut self, call: H) -> Option<H> {
        self.call.replace(call)
    }

    /// Restore a previous call-site identity.
    pub(crate) fn restore_call(&mut self, previous: Option<H>) {
        self.call = previous;
    }

    /// Install a value-argument ordinal and return the previous one for restoration.
    pub(crate) fn enter_argument(&mut self, argument: u32) -> Option<u32> {
        self.argument.replace(argument)
    }

    /// Restore a previous value-argument ordinal.
    pub(crate) fn restore_argument(&mut self, previous: Option<u32>) {
        self.argument = previous;
    }

    /// Install an optional return expression and return the previous one for restoration.
    pub(crate) fn enter_return_expr(&mut self, expr: Option<H>) -> Option<H> {
        match expr {
            Some(id) => self.return_expr.replace(id),
            None => self.return_expr,
        }
    }

    /// Restore a previous return expression.
    pub(crate) fn restore_return_expr(&mut self, previous: Option<H>) {
        self.return_expr = previous;
    }

    /// Temporarily clear both argument and return boundaries, returning both for restoration.
    pub(crate) fn clear_boundary(&mut self) -> (Option<u32>, Option<H>) {
        (self.argument.take(), self.return_expr.take())
    }

    /// Restore a boundary pair saved by [`Self::clear_boundary`].
    pub(crate) fn restore_boundary(&mut self, saved: (Option<u32>, Option<H>)) {
        self.argument = saved.0;
        self.return_expr = saved.1;
    }

    /// Enter a list-element relation when not already inside a field path or element.
    /// Returns whether this call activated the flag (pass back to [`Self::exit_element`]).
    pub(crate) fn enter_element(&mut self) -> bool {
        let outer = !self.element && self.fields.is_empty();
        self.element |= outer;
        outer
    }

    /// Restore list-element state paired with [`Self::enter_element`].
    pub(crate) fn exit_element(&mut self, outer: bool) {
        self.element &= !outer;
    }
}

/// Immutable per-run configuration supplied when constructing a [`super::TypeChecker`].
#[derive(Clone)]
pub(crate) struct CheckerConfig<'a> {
    /// Backend target selected for target-aware availability gates.
    pub(crate) target: Target,
    /// Whether backend-specific refusals apply, independently of rewrite policy.
    pub(crate) check_backend: bool,
    /// Whether `apud` coordinate binders erase their loop-proven `0 ‥ E` range.
    pub(crate) erase_coordinate_ranges: bool,
    /// Active Faber language edition for edition-gated semantic checks.
    pub(crate) edition: radix_diagnostics::Edition,
    /// Active reader-locale pack for intrinsic surface→canonical resolution.
    pub(crate) locale_pack: Option<&'a LocalePack>,
    /// Analyzed source text for quoting an inferring expression in a trap.
    pub(crate) source_text: Option<Arc<str>>,
}

impl CheckerConfig<'_> {
    /// Whether the configured target preserves authored expressions (Faber/FHIR).
    #[must_use]
    pub(crate) const fn preserves_authored_hir(&self) -> bool {
        crate::PassConfig::target_preserves_authored_hir(self.target)
    }

    /// Default configuration for `target` with backend checks enabled and no locale/source.
    #[must_use]
    pub(crate) const fn for_target(target: Target) -> Self {
        Self {
            target,
            check_backend: true,
            erase_coordinate_ranges: false,
            edition: radix_diagnostics::Edition::DEFAULT,
            locale_pack: None,
            source_text: None,
        }
    }
}

/// Store-boundary state consumed at landing expressions and tracked for `wrapping` rings.
#[derive(Default)]
pub(crate) struct StoreCheckState {
    /// Store position of the expression about to be checked; consumed by the next expression check.
    pub(super) pending: Option<store::StoreSite>,
    /// Initializer expression of the declaration store currently being checked.
    pub(crate) current_expr: Option<HirId>,
    /// Ring operators of a store into a `wrapping<W>` slot, keyed by first-operand ID.
    pub(crate) word_ring: FxHashMap<HirId, TypeId>,
    /// For an inferred local (`_`): span of the inferring expression quoted in an implicit-store trap.
    pub(crate) inferred_slot_sources: FxHashMap<DefId, Span>,
}

impl StoreCheckState {
    /// Install the active declaration store expression, returning the previous one.
    pub(crate) fn enter_expr(&mut self, expr: HirId) -> Option<HirId> {
        self.current_expr.replace(expr)
    }

    /// Restore a declaration store expression saved by [`Self::enter_expr`].
    pub(crate) fn restore_expr(&mut self, previous: Option<HirId>) {
        self.current_expr = previous;
    }
}

/// Member-access, lvalue-write, kernel-slice receiver, and index-proof suppression context.
#[derive(Debug, Clone, Default)]
pub(crate) struct AccessCheckState {
    /// The `genus` whose members are being checked, for `ego` vs `Genus.CONST` disambiguation.
    pub(crate) member_owner: Option<DefId>,
    /// Set by lvalue checking for the field access it is about to check.
    pub(crate) place_write: bool,
    /// Set while checking the receiver of a bracket access so a kernel slice binding is admitted.
    pub(crate) allow_kernel_slice_receiver: bool,
    /// Nesting depth of assignment-target checks suppressing eager index proofs.
    pub(crate) index_proof_suppressed: u32,
    /// Kernel-local bindings whose initializer is an admitted tensor range slice.
    pub(crate) kernel_slice_bindings: FxHashSet<DefId>,
}

impl AccessCheckState {
    /// Install the enclosing `genus` member owner, returning the previous owner.
    pub(crate) fn enter_member_owner(&mut self, owner: DefId) -> Option<DefId> {
        self.member_owner.replace(owner)
    }

    /// Restore a member owner saved by [`Self::enter_member_owner`].
    pub(crate) fn restore_member_owner(&mut self, previous: Option<DefId>) {
        self.member_owner = previous;
    }

    /// Set kernel-slice receiver admission, returning the previous flag.
    pub(crate) fn enter_kernel_slice_receiver(&mut self, allowed: bool) -> bool {
        std::mem::replace(&mut self.allow_kernel_slice_receiver, allowed)
    }

    /// Restore kernel-slice receiver admission saved by [`Self::enter_kernel_slice_receiver`].
    pub(crate) fn restore_kernel_slice_receiver(&mut self, previous: bool) {
        self.allow_kernel_slice_receiver = previous;
    }

    /// Set lvalue field-write posture for the upcoming field access.
    pub(crate) fn enter_place_write(&mut self, write: bool) {
        self.place_write = write;
    }

    /// Clear lvalue field-write posture after checking the access.
    pub(crate) fn clear_place_write(&mut self) {
        self.place_write = false;
    }
}

/// Single-step expression handoff slots consumed by the next expression or closure check.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExprHandoffState {
    /// Synthesized type of the last expression before expected-type unification replaced it with `error_type`.
    pub(crate) last_synthesized_type: Option<TypeId>,
    /// Node that produced the last synthesized type, if the ordinary exit ran.
    pub(crate) last_synthesized_expr: Option<HirId>,
    /// Receiver already checked by a method-rewrite probe to avoid double-checking.
    pub(crate) twin_probed_receiver: Option<(HirId, TypeId)>,
    /// Conversion arm selected by the innermost checked failable call.
    pub(crate) pending_conversion: Option<DefId>,
    /// Prepared shaped-comparison rewrite for a checked `.below`/`.beloweq`/`.above`/`.aboveeq` call.
    pub(crate) pending_shaped_compare: Option<super::ops::shaped_compare::ShapedCompareRewrite>,
    /// When set, the next checked closure's first parameter is a chorda scalar predicate slot.
    pub(crate) mark_chorda_scalar_closure_param: bool,
    /// When set, `check_conversion_rows` is probing candidate concrete policies for a
    /// symbolic `<via V>` conversion; recovery expressions are already checked once by the
    /// caller and must not be re-typechecked per probe.
    pub(crate) probing_conversion_policy: bool,
}

impl ExprHandoffState {
    /// Arm or disarm the scalar-predicate closure-parameter handoff flag, returning the previous value.
    pub(crate) fn enter_chorda_scalar_closure_param(&mut self, armed: bool) -> bool {
        std::mem::replace(&mut self.mark_chorda_scalar_closure_param, armed)
    }

    /// Restore the flag saved by [`Self::enter_chorda_scalar_closure_param`].
    pub(crate) fn restore_chorda_scalar_closure_param(&mut self, previous: bool) {
        self.mark_chorda_scalar_closure_param = previous;
    }
}

/// Monotonic allocators for synthetic HIR node and local definition identities.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SyntheticIds {
    pub(crate) next_hir_id: u32,
    pub(crate) next_synthetic_def: u32,
}

impl Default for SyntheticIds {
    fn default() -> Self {
        Self {
            next_hir_id: u32::MAX / 2,
            next_synthetic_def: radix_types::HIR_SYNTHETIC_DEF_ID_BASE,
        }
    }
}

/// Type alias for the concrete per-checker assertion undo stack.
pub(super) type CheckerAssertStack =
    AssertRefinementStack<DefId, BindingInfo, flow_range::RangeUndo, ((DefId, u32), (DefId, u32))>;
