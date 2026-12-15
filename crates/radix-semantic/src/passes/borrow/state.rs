//! Pure state machines, binding metadata, and module indexes for the borrow checker.
//!
//! This submodule owns the data structures that separate long-lived module
//! contracts ([`ModuleIndex`]) from per-body analysis state ([`BodyState`]).
//! Resetting between functions or constants replaces `BodyState` wholesale so
//! no per-body flag or table can leak across bodies.
//!
//! Three pure state machines live here without HIR, type-table, or I/O
//! dependencies so bounded model checks in `state_proof_test.rs` and
//! `borrow_proof_test.rs` can exhaustively verify their invariants:
//!
//! - [`BorrowLedger`]: per-root move flags, mutually exclusive whole-root
//!   borrows ([`WholeBorrow`]), field borrows, region borrows, and LIFO scope
//!   release.
//! - [`LexicalScope`]: explicit inherit-vs-restore frames for blocks/loops
//!   ([`BlockFrame`]) versus closures ([`ClosureFrame`]).
//! - [`BodyControl`]: assignment flow-depth (`Must` vs `May`), one-shot return
//!   position ([`ExprPosition`]), and host-vs-kernel body mode ([`BodyKind`]).

use super::super::borrow_region_cfg::CfgNodeId;
use crate::{AccessMarker, ParamType};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_types::TypeId;
use std::num::NonZeroU32;

/// Checking policy selected by the public entry point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CheckPolicy {
    /// Target-neutral access-mode checks (`analyze_modes*`).
    ModesOnly,
    /// Declared access checks plus the retained Rust-lifetime approximation (`analyze*`).
    RustLifetime,
}

impl CheckPolicy {
    /// Whether the legacy Rust-lifetime approximation is active.
    pub(super) fn is_rust_lifetime(self) -> bool {
        matches!(self, Self::RustLifetime)
    }
}

/// Execution domain of the body currently being checked.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(in super::super) enum BodyKind {
    /// Host function, method, constant initializer, or executable entry block.
    #[default]
    Host,
    /// Kernel or kernel fragment whose tensor parameters name device buffers.
    Kernel,
}

impl BodyKind {
    /// Whether the current body is a kernel or kernel fragment.
    pub(in super::super) fn is_kernel(self) -> bool {
        matches!(self, Self::Kernel)
    }
}

/// One-shot return-position flag consumed by the next `visit_expr` call.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) enum ExprPosition {
    /// Ordinary value expression (not directly returned from the enclosing body).
    #[default]
    Value,
    /// Expression in tail/return position; only value-producing branches rearm it.
    Return,
}

/// How a binding's `bind_alias_roots` entry is written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Rebind {
    /// A new declaration: no earlier name or entry exists.
    Fresh,
    /// A rebind that runs whenever control reaches it.
    Must,
    /// A rebind that may not run, or whose effect may not stay local.
    May,
}

/// A named storage place in this module's definition and symbol namespaces.
///
/// The field path is ordered from the root outward; an empty path names the
/// whole binding. Unlike borrow roots, these keys distinguish sibling fields
/// for `CopyInto`, call-argument borrows, and kernel argument exclusivity.
/// Indexes and dereferences have no key, so a projection through them names
/// its whole root.
pub(super) type PlaceKey = (DefId, Vec<Symbol>);

/// Storage provenance recorded for one field path of a record root.
#[derive(Clone)]
pub(super) enum FieldProvenance {
    /// Storage places the field currently aliases; empty means known-fresh
    /// (a literal, `copy`, `materialize()`, or a fresh call/conversion result).
    Known(Vec<PlaceKey>),
    /// Initialized or assigned from an expression whose storage provenance
    /// could not be determined, so the field conservatively overlaps siblings.
    Unknown,
}

/// A record root's row for one field: the field path and its recorded storage
/// provenance.
pub(super) type FieldRow = (Vec<Symbol>, FieldProvenance);

/// One declared field of an indexed record.
///
/// `mutable` reads the authored field modifier: source `varia` (en `mut`)
/// lowers to `FieldModifier::Varia`, while `sit` and `fixum` are read-only
/// after construction and an unmarked field has no modifier. A `mut` access
/// marker on the field type also makes the field writable.
#[derive(Clone)]
pub(super) struct RecordField {
    /// Field name used by struct literals and field paths.
    pub(super) name: Symbol,
    /// Declared type after access-marker peeling; used for tensor and
    /// storage-sharing classification at a divergence point.
    pub(super) ty: TypeId,
    /// The field is a tensor, so a sibling tensor field may not share it.
    pub(super) tensor: bool,
    /// The field is writable (`varia` or a `mut` view).
    pub(super) mutable: bool,
}

/// Access demand of a retained borrow, independent of the source's type marker.
///
/// The direct-root checks enforce these exclusions. Cross-alias queries use
/// `conflicting_borrow_on_storage`, whose region handling is narrower.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in super::super) enum BorrowKind {
    /// Allows other shared borrows of the root but excludes mutation.
    Shared,
    /// Excludes both shared and mutable access to the root.
    Mutable,
}

/// Whole-root scope-retained borrow state.
///
/// Representing shared count and exclusive state as one enum makes
/// simultaneous whole-root shared and mutable borrows unrepresentable.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(in super::super) enum WholeBorrow {
    /// No scope-retained whole-root borrow is active.
    #[default]
    None,
    /// One or more scope-retained shared borrows without a region key.
    Shared(NonZeroU32),
    /// A scope-retained exclusive borrow without a region key.
    Mutable,
}

impl WholeBorrow {
    /// Whether at least one whole-root shared borrow is active.
    pub(in super::super) fn is_shared(self) -> bool {
        matches!(self, Self::Shared(_))
    }

    /// Whether a whole-root exclusive borrow is active.
    pub(in super::super) fn is_mutable(self) -> bool {
        matches!(self, Self::Mutable)
    }

    /// Acquire one whole-root shared borrow. Callers reject conflicts first.
    pub(in super::super) fn acquire_shared(&mut self) {
        *self = match *self {
            Self::None => Self::Shared(NonZeroU32::MIN),
            Self::Shared(count) => Self::Shared(count.saturating_add(1)),
            Self::Mutable => Self::Mutable,
        };
    }

    /// Release one whole-root shared borrow, saturating at `None` during recovery.
    pub(in super::super) fn release_shared(&mut self) {
        if let Self::Shared(count) = *self {
            *self = NonZeroU32::new(count.get() - 1).map_or(Self::None, Self::Shared);
        }
    }

    /// Acquire a whole-root exclusive borrow. Callers reject conflicts first.
    pub(in super::super) fn acquire_mutable(&mut self) {
        if matches!(*self, Self::None) {
            *self = Self::Mutable;
        }
    }

    /// Release a whole-root exclusive borrow.
    pub(in super::super) fn release_mutable(&mut self) {
        if matches!(*self, Self::Mutable) {
            *self = Self::None;
        }
    }
}

/// One borrow tied to a borrowing local, retained on the source's `BorrowState`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct TrackedRegionBorrow {
    /// Local whose inferred region determines when the borrow stops conflicting.
    pub(super) borrower: DefId,
    /// Root of the borrowed value; matched against region provenance.
    pub(super) source: DefId,
    /// Field path on `source` (`[]` for a whole-root borrow).
    pub(super) source_path: Vec<Symbol>,
    /// Shared borrows block writes; mutable borrows also block reads.
    pub(super) kind: BorrowKind,
}

/// Per-definition ownership state tracked at the root value level.
///
/// Moves and region borrows stay whole-root: a moved root or a live region
/// borrow conflicts with every field path on it. Whole-root shared and
/// exclusive borrows live in [`WholeBorrow`]; field borrows are tracked per
/// root by field path in `field_borrows`, so sibling paths of one record root
/// can carry simultaneous borrows while whole-root access still conflicts with
/// each of them.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(super) struct BorrowState {
    /// A whole-root transfer has made this binding unavailable until revived.
    pub(super) moved: bool,
    /// Mutually exclusive scope-retained whole-root shared/mutable borrow state.
    pub(super) whole: WholeBorrow,
    /// Scope-retained borrows of one field path of this root, registered with
    /// [`ScopeBorrow::FlaggedField`] and released by path at scope exit.
    /// Whole-root borrows never land here, so paths are non-empty.
    pub(super) field_borrows: Vec<(Vec<Symbol>, BorrowKind)>,
    /// Borrows keyed by the borrowing local, including tensor-view binds.
    /// Supplied regions can shorten their conflicts; missing region facts
    /// conservatively retain them to scope exit.
    pub(super) region_borrows: Vec<TrackedRegionBorrow>,
}

impl BorrowState {
    /// Whole-root exclusive access, or any outstanding field borrow carrying
    /// it: whole-root reads, writes, moves and new whole-root borrows conflict.
    pub(super) fn any_mutable(&self) -> bool {
        self.whole.is_mutable()
            || self
                .field_borrows
                .iter()
                .any(|(_, kind)| matches!(kind, BorrowKind::Mutable))
    }

    /// A whole-root shared borrow, or any outstanding field borrow carrying it.
    pub(super) fn any_shared(&self) -> bool {
        self.whole.is_shared()
            || self
                .field_borrows
                .iter()
                .any(|(_, kind)| matches!(kind, BorrowKind::Shared))
    }

    /// Whether this root has no active borrows of any kind (whole, field, or region).
    pub(super) fn has_no_borrows(&self, mutable_only: bool) -> bool {
        !self.whole.is_mutable()
            && (mutable_only || !self.whole.is_shared())
            && self.field_borrows.is_empty()
            && self.region_borrows.is_empty()
    }
}

/// A borrow registered against the innermost `BorrowScope`.
///
/// `Region` entries borrow the block-scope lifetime (they are dropped when
/// the block exits) but their conflict decision while in scope belongs to the
/// region engine.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum ScopeBorrow {
    /// Release a counter/flag borrow from the source root at scope exit.
    Flagged(DefId, BorrowKind),
    /// Remove the first recorded `(path, kind)` field borrow from the source
    /// root at scope exit; registration and release are one-to-one.
    FlaggedField(DefId, Vec<Symbol>, BorrowKind),
    /// Remove tracked entries stored on `source` for `borrower` at scope exit;
    /// the source/borrower pair is the release key, not a region-vector index.
    Region { source: DefId, borrower: DefId },
}

/// Release ledger for one HIR block, branch arm, closure, or call scope.
///
/// Only borrow registrations are undone at exit; moves, aliases, and usage
/// summaries are not rolled back by popping a scope.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(super) struct BorrowScope {
    /// Successful borrows made in this scope; empty means no release work.
    pub(super) borrows: Vec<ScopeBorrow>,
}

/// Pure ownership and scoped-borrow state machine for one analyzed body.
///
/// Tracks per-root move flags and active borrows alongside a LIFO release
/// stack. Registration outside any scope stays active until the next body
/// reset; popping a scope releases only borrows, never move flags.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(in super::super) struct BorrowLedger {
    /// Root state, created lazily as well as for declarations; absence is unused state.
    states: FxHashMap<DefId, BorrowState>,
    /// Declaring scope index for each binding introduced via [`Self::ensure_state`]:
    /// `Some(index)` for a block- or closure-local binding, `None` for a function parameter.
    /// Re-pointing a binding inside a nested block registers its region release in the
    /// binding's declaring scope rather than the inner block.
    decl_scopes: FxHashMap<DefId, Option<usize>>,
    /// Nested release ledgers, innermost last.
    scopes: Vec<BorrowScope>,
}

impl BorrowLedger {
    /// Introduce an available, unborrowed root without clearing earlier facts, recording its
    /// declaring scope depth if not yet seen.
    pub(super) fn ensure_state(&mut self, def_id: DefId) {
        self.states.entry(def_id).or_default();
        self.decl_scopes
            .entry(def_id)
            .or_insert_with(|| self.scopes.len().checked_sub(1));
    }

    /// Whether a local source is declared inside the destination's scope. Function
    /// parameters share the outermost body scope for this comparison.
    pub(super) fn source_scope_is_shorter(&self, source: DefId, destination: DefId) -> bool {
        matches!(
            (self.decl_scopes.get(&source), self.decl_scopes.get(&destination)),
            (Some(Some(source)), Some(destination)) if *source > destination.unwrap_or(0)
        )
    }

    /// Borrow state for `def_id`, if any has been recorded.
    pub(super) fn get(&self, def_id: DefId) -> Option<&BorrowState> {
        self.states.get(&def_id)
    }

    /// Mutable borrow state for `def_id`, inserting a default entry if absent.
    pub(super) fn entry_mut(&mut self, def_id: DefId) -> &mut BorrowState {
        self.states.entry(def_id).or_default()
    }

    /// Whether `def_id` is currently marked moved.
    pub(in super::super) fn is_moved(&self, def_id: DefId) -> bool {
        self.states.get(&def_id).is_some_and(|state| state.moved)
    }

    /// Mark `def_id` moved, creating an entry if absent.
    pub(in super::super) fn mark_moved(&mut self, def_id: DefId) {
        self.states.entry(def_id).or_default().moved = true;
    }

    /// Clear `def_id`'s moved flag without creating a state entry if absent.
    pub(super) fn revive(&mut self, def_id: DefId) {
        if let Some(state) = self.states.get_mut(&def_id) {
            state.moved = false;
        }
    }

    /// Snapshot all definition IDs currently tracked in the ledger.
    pub(super) fn known_defs(&self) -> FxHashSet<DefId> {
        self.states.keys().copied().collect()
    }

    /// Snapshot all definition IDs currently carrying the `moved` flag.
    pub(super) fn snapshot_moved(&self) -> FxHashSet<DefId> {
        self.states
            .iter()
            .filter(|(_, state)| state.moved)
            .map(|(def_id, _)| *def_id)
            .collect()
    }

    /// Restore `moved` flags on all currently known definitions from `moved`,
    /// leaving borrow counts, field borrows, region borrows, and scopes intact.
    pub(super) fn restore_moved(&mut self, moved: &FxHashSet<DefId>) {
        for (def_id, state) in &mut self.states {
            state.moved = moved.contains(def_id);
        }
    }

    /// Start a borrow-release boundary without snapshotting move state.
    pub(in super::super) fn push_scope(&mut self) {
        self.scopes.push(BorrowScope::default());
    }

    /// Undo successful borrow registrations for the innermost scope, leaving
    /// moves untouched. An empty stack is tolerated.
    pub(in super::super) fn pop_scope(&mut self) {
        let Some(scope) = self.scopes.pop() else {
            return;
        };
        for borrow in scope.borrows {
            self.release_borrow(borrow);
        }
    }

    /// Release one previously recorded scope borrow entry.
    fn release_borrow(&mut self, borrow: ScopeBorrow) {
        match borrow {
            ScopeBorrow::Flagged(def_id, kind) => {
                let Some(state) = self.states.get_mut(&def_id) else {
                    return;
                };
                match kind {
                    BorrowKind::Shared => state.whole.release_shared(),
                    BorrowKind::Mutable => state.whole.release_mutable(),
                }
            }
            ScopeBorrow::FlaggedField(def_id, path, kind) => {
                let Some(state) = self.states.get_mut(&def_id) else {
                    return;
                };
                if let Some(index) =
                    state
                        .field_borrows
                        .iter()
                        .position(|(recorded, recorded_kind)| {
                            *recorded_kind == kind && *recorded == path
                        })
                {
                    state.field_borrows.remove(index);
                }
            }
            ScopeBorrow::Region { source, borrower } => {
                // The borrowing block exited; region liveness no longer
                // decides this borrow, matching the old release point.
                if let Some(state) = self.states.get_mut(&source) {
                    state
                        .region_borrows
                        .retain(|tracked| tracked.borrower != borrower);
                }
            }
        }
    }

    /// Register a conflict-free borrow against `(def_id, path)` and record its
    /// release entry in the innermost active scope, if any.
    pub(in super::super) fn record_borrow(
        &mut self,
        def_id: DefId,
        path: Vec<Symbol>,
        borrower: Option<DefId>,
        kind: BorrowKind,
    ) {
        let state = self.states.entry(def_id).or_default();
        if let Some(borrower) = borrower {
            state.region_borrows.push(TrackedRegionBorrow {
                borrower,
                source: def_id,
                source_path: path,
                kind,
            });
            let target_scope = self
                .decl_scopes
                .get(&borrower)
                .copied()
                .unwrap_or_else(|| self.scopes.len().checked_sub(1));
            if let Some(scope_idx) = target_scope
                && let Some(scope) = self.scopes.get_mut(scope_idx)
            {
                scope.borrows.push(ScopeBorrow::Region {
                    source: def_id,
                    borrower,
                });
            }
            return;
        }
        if path.is_empty() {
            match kind {
                BorrowKind::Shared => state.whole.acquire_shared(),
                BorrowKind::Mutable => state.whole.acquire_mutable(),
            }
            self.record_scope_entry(ScopeBorrow::Flagged(def_id, kind));
            return;
        }
        state.field_borrows.push((path.clone(), kind));
        self.record_scope_entry(ScopeBorrow::FlaggedField(def_id, path, kind));
    }

    /// Append a release entry to the innermost open scope, if one exists.
    fn record_scope_entry(&mut self, entry: ScopeBorrow) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.borrows.push(entry);
        }
    }

    /// Current scope nesting depth (used by model-check proofs).
    #[cfg(test)]
    pub(in super::super) fn scope_depth(&self) -> usize {
        self.scopes.len()
    }
}

/// Saved lexical visibility for a block or loop scope.
///
/// Restoring a `BlockFrame` rolls back `named_roots` and `bounded_buffer_roots`
/// while preserving `bounded_return_params` (which belongs to the enclosing
/// callable, not inner blocks).
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct BlockFrame {
    named_roots: FxHashSet<DefId>,
    bounded_buffer_roots: FxHashSet<DefId>,
}

/// Saved lexical visibility for a closure boundary.
///
/// Restoring a `ClosureFrame` rolls back `named_roots`, `bounded_buffer_roots`,
/// and `bounded_return_params` so closure parameters do not leak into the
/// enclosing function's return checks.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct ClosureFrame {
    named_roots: FxHashSet<DefId>,
    bounded_buffer_roots: FxHashSet<DefId>,
    bounded_return_params: FxHashSet<DefId>,
}

/// Lexical capture and bounded-return visibility sets for the current scope.
///
/// Inherit-vs-restore policy per field:
/// - `named_roots`: inherited into inner blocks, loops, and closures; restored on exit.
/// - `bounded_buffer_roots`: inherited into inner blocks, loops, and closures; restored on exit.
/// - `bounded_return_params`: inherited across blocks and loops (never rolled back by blocks);
///   inherited into closures and restored when leaving the closure.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(in super::super) struct LexicalScope {
    /// Named places visible at the current lexical location. Capture checks use
    /// this to recognize bounded values projected from a record or container.
    pub(in super::super) named_roots: FxHashSet<DefId>,
    /// Named bounded-buffer places visible before entering a closure.
    pub(in super::super) bounded_buffer_roots: FxHashSet<DefId>,
    /// Parameter identities, including closure parameters, for return checks.
    pub(in super::super) bounded_return_params: FxHashSet<DefId>,
}

impl LexicalScope {
    /// Snapshot the block-local fields before entering a block or loop.
    pub(super) fn enter_block(&self) -> BlockFrame {
        BlockFrame {
            named_roots: self.named_roots.clone(),
            bounded_buffer_roots: self.bounded_buffer_roots.clone(),
        }
    }

    /// Restore block-local visibility on exit while preserving `bounded_return_params`.
    pub(super) fn exit_block(&mut self, frame: BlockFrame) {
        self.named_roots = frame.named_roots;
        self.bounded_buffer_roots = frame.bounded_buffer_roots;
    }

    /// Snapshot all lexical visibility fields before entering a closure body.
    pub(super) fn enter_closure(&self) -> ClosureFrame {
        ClosureFrame {
            named_roots: self.named_roots.clone(),
            bounded_buffer_roots: self.bounded_buffer_roots.clone(),
            bounded_return_params: self.bounded_return_params.clone(),
        }
    }

    /// Restore all lexical visibility fields when leaving a closure body.
    pub(super) fn exit_closure(&mut self, frame: ClosureFrame) {
        self.named_roots = frame.named_roots;
        self.bounded_buffer_roots = frame.bounded_buffer_roots;
        self.bounded_return_params = frame.bounded_return_params;
    }

    /// Record a visible binding, optionally marking it as a bounded buffer.
    pub(in super::super) fn bind_local(&mut self, def_id: DefId, is_bounded_buffer: bool) {
        self.named_roots.insert(def_id);
        if is_bounded_buffer {
            self.bounded_buffer_roots.insert(def_id);
        }
    }

    /// Record a visible parameter, optionally marking bounded-buffer and borrowed-return status.
    pub(in super::super) fn bind_param(
        &mut self,
        def_id: DefId,
        is_bounded_buffer: bool,
        borrowed_return: bool,
    ) {
        self.bind_local(def_id, is_bounded_buffer);
        if borrowed_return {
            self.bounded_return_params.insert(def_id);
        }
    }
}

/// Compact per-binding declaration and access-classification bitset.
///
/// Replaces 11 separate `FxHashSet<DefId>` fields on `BorrowChecker` with one
/// bitfield per binding inside [`BindingInfo`].
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(in super::super) struct BindingFlags(u16);

impl BindingFlags {
    /// Binding whose declared type carries a `ref` access fact.
    pub(in super::super) const REF_ROOT: u16 = 1 << 0;
    /// Binding whose declared type carries a `mut` access fact.
    pub(in super::super) const MUT_ROOT: u16 = 1 << 1;
    /// Binding whose declared type is an exclusive `own`/`copy` value.
    pub(in super::super) const OWN_ROOT: u16 = 1 << 2;
    /// Binding whose declared type acquires a duplicate-then-own `copy` value.
    pub(in super::super) const COPY_ROOT: u16 = 1 << 3;
    /// Parameter declared `mut` (`in` mode or a `mut` access marker).
    pub(in super::super) const MUT_PARAM: u16 = 1 << 4;
    /// Local declared `const`/`fixum`: not a writable place.
    pub(in super::super) const IMMUTABLE_LOCAL: u16 = 1 << 5;
    /// Parameter with no access marker (read-only to the callee).
    pub(in super::super) const UNMARKED_PARAM: u16 = 1 << 6;
    /// Nonexclusive reference-model local bound from a `de` parameter or another such alias.
    pub(in super::super) const DE_ALIAS: u16 = 1 << 7;
    /// Aggregate alias bound `const`: typecheck already rejects direct writes through it.
    pub(in super::super) const CONST_AGG_ALIAS: u16 = 1 << 8;
    /// Tensor parameter written without any access marker (read-only).
    pub(in super::super) const NONMUT_TENSOR_PARAM: u16 = 1 << 9;
    /// Non-tensor aggregate parameter written without any access marker (read-only).
    pub(in super::super) const NONMUT_AGG_PARAM: u16 = 1 << 10;

    /// Set a flag bit.
    pub(super) fn set(&mut self, bit: u16) {
        self.0 |= bit;
    }

    /// Clear a flag bit.
    pub(super) fn clear(&mut self, bit: u16) {
        self.0 &= !bit;
    }

    /// Test whether a flag bit is set.
    pub(super) fn contains(self, bit: u16) -> bool {
        self.0 & bit != 0
    }
}

/// Usage summary for one function parameter after traversing its body.
///
/// This is policy state rather than ownership state: it decides whether the
/// declared access fact is stronger than the function actually needs.
#[derive(Clone, Copy)]
pub(super) struct ParamUsage {
    /// Authored parameter mode, used for `de` protection and forwarding demand.
    pub(super) mode: HirParamMode,
    /// Declared type access marker; `None` means unmarked, not unknown.
    pub(super) marker: Option<AccessMarker>,
    /// Parameter declaration span, where unused-mode warnings are attached.
    pub(super) span: Span,
    /// Independent parameter-use observations, packed as a compact fact set.
    pub(super) facts: ParamUsageFacts,
}

#[derive(Clone, Copy, Default)]
pub(super) struct ParamUsageFacts(u8);

impl ParamUsageFacts {
    pub(super) const MUTATED: u8 = 1 << 0;
    pub(super) const SHARED_INTO_VAR: u8 = 1 << 1;
    pub(super) const PASSED_IN_OR_EX: u8 = 1 << 2;
    pub(super) const PASSED_EX: u8 = 1 << 3;
    pub(super) const RETURNED: u8 = 1 << 4;
    pub(super) const MOVED: u8 = 1 << 5;

    pub(super) fn record(&mut self, fact: u8) {
        self.0 |= fact;
    }

    pub(super) fn contains(self, fact: u8) -> bool {
        self.0 & fact != 0
    }
}

/// Mutually exclusive read-only parameter origin aliased by a binding.
///
/// A binding initialized by `←` or `itera` aliases at most one read-only
/// parameter origin, either tensor-typed or non-tensor aggregate-typed.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) enum NonMutAlias {
    /// Not an alias of a non-`mut` tensor or aggregate parameter.
    #[default]
    None,
    /// Nonexclusive tensor `←` alias of a non-`mut` tensor parameter.
    Tensor(DefId),
    /// Nonexclusive `←` or `itera` alias of a non-`mut` aggregate parameter or `const` local.
    Aggregate(DefId),
}

/// Unified per-binding declaration metadata for one body.
#[derive(Default)]
pub(super) struct BindingInfo {
    /// Source spelling of a parameter or local, for conflict diagnostics.
    pub(super) name: Option<Symbol>,
    /// Static access-mode and mutability flags for this definition.
    pub(super) flags: BindingFlags,
    /// Parameter demand summary (present only for the current function's parameters).
    pub(super) param_usage: Option<ParamUsage>,
    /// Tentative unmarked own-bind RHS span; a later use blames this span.
    pub(super) unmarked_own_bind: Option<Span>,
    /// Read-only tensor or aggregate origin this binding currently aliases.
    pub(super) nonmut_alias: NonMutAlias,
}

/// Per-body table of binding names, declaration flags, parameter usage, and
/// read-only alias origins, keyed by `DefId`.
#[derive(Default)]
pub(in super::super) struct BindingTable {
    entries: FxHashMap<DefId, BindingInfo>,
}

impl BindingTable {
    /// Record the source symbol for `def_id`.
    pub(in super::super) fn set_name(&mut self, def_id: DefId, name: Symbol) {
        self.entries.entry(def_id).or_default().name = Some(name);
    }

    /// Look up the source symbol recorded for `def_id`.
    pub(super) fn name(&self, def_id: DefId) -> Option<Symbol> {
        self.entries.get(&def_id).and_then(|info| info.name)
    }

    /// Set one [`BindingFlags`] bit on `def_id`.
    pub(in super::super) fn set_flag(&mut self, def_id: DefId, bit: u16) {
        self.entries.entry(def_id).or_default().flags.set(bit);
    }

    /// Test whether `def_id` carries one [`BindingFlags`] bit.
    pub(in super::super) fn has_flag(&self, def_id: DefId, bit: u16) -> bool {
        self.entries
            .get(&def_id)
            .is_some_and(|info| info.flags.contains(bit))
    }

    /// Record parameter usage metadata for `def_id`.
    pub(super) fn set_param_usage(&mut self, def_id: DefId, usage: ParamUsage) {
        self.entries.entry(def_id).or_default().param_usage = Some(usage);
    }

    /// Borrow parameter usage metadata for `def_id`, if it is a parameter of the current body.
    pub(super) fn param_usage(&self, def_id: DefId) -> Option<&ParamUsage> {
        self.entries
            .get(&def_id)
            .and_then(|info| info.param_usage.as_ref())
    }

    /// Mutably borrow parameter usage metadata for `def_id`.
    pub(super) fn param_usage_mut(&mut self, def_id: DefId) -> Option<&mut ParamUsage> {
        self.entries
            .get_mut(&def_id)
            .and_then(|info| info.param_usage.as_mut())
    }

    /// Iterate all recorded parameter usage summaries in the current body.
    pub(super) fn param_usages(&self) -> impl Iterator<Item = &ParamUsage> {
        self.entries
            .values()
            .filter_map(|info| info.param_usage.as_ref())
    }

    /// Whether `def_id` is a `de` parameter of the current function.
    pub(super) fn is_de_param(&self, def_id: DefId) -> bool {
        self.param_usage(def_id)
            .is_some_and(|usage| matches!(usage.mode, HirParamMode::Ref))
    }

    /// Record a tentative unmarked own-bind span for `def_id`.
    pub(super) fn set_unmarked_own_bind(&mut self, def_id: DefId, span: Span) {
        self.entries.entry(def_id).or_default().unmarked_own_bind = Some(span);
    }

    /// Take and clear a tentative unmarked own-bind span for `def_id`.
    pub(super) fn take_unmarked_own_bind(&mut self, def_id: DefId) -> Option<Span> {
        self.entries
            .get_mut(&def_id)
            .and_then(|info| info.unmarked_own_bind.take())
    }

    /// Clear non-`mut` read-only alias tracking and const-aggregate flag for `def_id`.
    pub(super) fn clear_nonmut_alias(&mut self, def_id: DefId) {
        if let Some(info) = self.entries.get_mut(&def_id) {
            info.nonmut_alias = NonMutAlias::None;
            info.flags.clear(BindingFlags::CONST_AGG_ALIAS);
        }
    }

    /// Record a non-`mut` tensor or aggregate alias origin for `def_id`.
    pub(super) fn set_nonmut_alias(&mut self, def_id: DefId, alias: NonMutAlias) {
        self.entries.entry(def_id).or_default().nonmut_alias = alias;
    }

    /// The non-`mut` tensor parameter a binding is or aliases, if any.
    pub(super) fn nonmut_tensor_origin(&self, def_id: DefId) -> Option<DefId> {
        let info = self.entries.get(&def_id)?;
        if info.flags.contains(BindingFlags::NONMUT_TENSOR_PARAM) {
            return Some(def_id);
        }
        match info.nonmut_alias {
            NonMutAlias::Tensor(origin) => Some(origin),
            NonMutAlias::None | NonMutAlias::Aggregate(_) => None,
        }
    }

    /// The non-`mut` aggregate parameter a binding is or aliases, if any.
    pub(super) fn nonmut_agg_origin(&self, def_id: DefId) -> Option<DefId> {
        let info = self.entries.get(&def_id)?;
        if info.flags.contains(BindingFlags::NONMUT_AGG_PARAM) {
            return Some(def_id);
        }
        match info.nonmut_alias {
            NonMutAlias::Aggregate(origin) => Some(origin),
            NonMutAlias::None | NonMutAlias::Tensor(_) => None,
        }
    }

    /// Like [`Self::nonmut_agg_origin`], but only for non-`const` aliases: a
    /// direct write through the parameter itself is already rejected by typecheck.
    pub(super) fn nonmut_agg_alias_origin(&self, def_id: DefId) -> Option<DefId> {
        let info = self.entries.get(&def_id)?;
        if info.flags.contains(BindingFlags::CONST_AGG_ALIAS) {
            return None;
        }
        match info.nonmut_alias {
            NonMutAlias::Aggregate(origin) => Some(origin),
            NonMutAlias::None | NonMutAlias::Tensor(_) => None,
        }
    }
}

/// Per-body record-field storage provenance tables.
///
/// Tracks field-level storage rows for record roots, their declared struct
/// `DefId`s for sibling-path overlap classification, and roots whose field
/// provenance is unknown.
#[derive(Default)]
pub(in super::super) struct RecordProvenance {
    /// Per record root, the places each field currently holds.
    pub(super) field_storage: FxHashMap<DefId, Vec<FieldRow>>,
    /// Element sources of literal list fields, when all elements are known places.
    pub(super) field_elements: FxHashMap<DefId, Vec<FieldRow>>,
    /// Declared record type of roots whose projections appear in field provenance.
    pub(super) record_root_types: FxHashMap<DefId, DefId>,
    /// Record bindings whose field provenance is unknown (conservatively overlapping).
    pub(in super::super) unknown_field_provenance: FxHashSet<DefId>,
}

/// Per-body storage aliasing and tensor-view provenance tables.
#[derive(Default)]
pub(in super::super) struct AliasState {
    /// Read-only tensor view locals mapped to possible backing roots.
    pub(super) tensor_view_roots: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Bounded reference view locals mapped to their backing roots.
    pub(super) bounded_view_roots: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Bindings with storage-sharing types mapped to possible source places.
    pub(super) bind_alias_roots: FxHashMap<DefId, FxHashSet<PlaceKey>>,
    /// Containers initialized from list or tuple literals, mapped to element storage.
    pub(super) element_alias_roots: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Record-field provenance and root record types.
    pub(in super::super) records: RecordProvenance,
}

/// Per-body control-flow depth, return-position cursor, kernel mode, and region node.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(in super::super) struct BodyControl {
    /// Alias-update nesting counter: non-assignment statements and assignment
    /// subexpressions increase it; block tails inherit the enclosing depth.
    flow_depth: u32,
    /// Consumed by the next expression visit; only value-producing branches rearm it.
    expr_position: ExprPosition,
    /// Declared return type of the enclosing function.
    pub(in super::super) ret_ty: Option<TypeId>,
    /// Callable inputs that may supply a returned bounded view: `ref` parameters and borrowed receiver.
    pub(in super::super) return_params: FxHashSet<DefId>,
    /// Host vs kernel execution domain of the current body.
    pub(in super::super) body_kind: BodyKind,
    /// Active `page P` generic type parameter names in the current function.
    pub(in super::super) page_params: FxHashSet<Symbol>,
    /// Most recently selected statement's CFG node for region-liveness queries.
    pub(super) stmt_node: Option<CfgNodeId>,
}

impl BodyControl {
    /// Enter a non-assignment statement or nested assignment subexpression.
    pub(in super::super) fn enter_nested_flow(&mut self) {
        self.flow_depth += 1;
    }

    /// Leave a non-assignment statement or nested assignment subexpression.
    pub(super) fn exit_nested_flow(&mut self) {
        self.flow_depth = self.flow_depth.saturating_sub(1);
    }

    /// Select `Rebind::Must` for a straight-line top-level assignment, or `May` when nested.
    pub(super) fn assign_rebind(&self) -> Rebind {
        if self.flow_depth == 0 {
            Rebind::Must
        } else {
            Rebind::May
        }
    }

    /// Arm return-position checking for the immediately following expression visit.
    pub(in super::super) fn arm_return(&mut self) {
        self.expr_position = ExprPosition::Return;
    }

    /// Consume the return-position flag, resetting it to `ExprPosition::Value`.
    pub(in super::super) fn take_return(&mut self) -> bool {
        let was_return = matches!(self.expr_position, ExprPosition::Return);
        self.expr_position = ExprPosition::Value;
        was_return
    }

    /// Current alias flow-depth (used by model-check proofs).
    #[cfg(test)]
    pub(in super::super) fn flow_depth(&self) -> u32 {
        self.flow_depth
    }

    /// Current expression-position state (used by model-check proofs).
    #[cfg(test)]
    pub(super) fn expr_position(&self) -> ExprPosition {
        self.expr_position
    }
}

/// Complete per-body analysis state, replaced wholesale by `BorrowChecker::reset`.
#[derive(Default)]
pub(in super::super) struct BodyState {
    /// Ownership and scoped borrow release ledger.
    pub(in super::super) ledger: BorrowLedger,
    /// Lexical capture and bounded-return visibility sets.
    pub(in super::super) lexical: LexicalScope,
    /// Per-binding names, flags, parameter usage, and read-only alias origins.
    pub(in super::super) bindings: BindingTable,
    /// Storage aliasing, element provenance, tensor views, and record fields.
    pub(in super::super) aliases: AliasState,
    /// Flow depth, return position, kernel flag, page params, and statement CFG cursor.
    pub(in super::super) control: BodyControl,
    /// One may-be-moved snapshot per installed error sink (innermost last).
    pub(super) error_marks: Vec<Option<super::own_arg::FlowMarks>>,
}

/// Indexed declaration contract for one function or method `DefId`.
#[derive(Default)]
pub(super) struct FunctionContract {
    /// Declared parameter modes and access-marked types.
    pub(super) params: Vec<ParamType>,
    /// Parameter positions that can supply every explicit value return, when proven.
    pub(super) return_params: Option<FxHashSet<usize>>,
    /// Whether this function is a kernel or kernel fragment.
    pub(super) is_kernel: bool,
}

/// Indexed declaration contract for one `(class, method)` pair.
#[derive(Default)]
pub(super) struct MethodContract {
    /// Parameter contract declared on a local struct in this module (preferred over imported).
    pub(super) local: Option<Vec<ParamType>>,
    /// Parameter contract imported through a file interface.
    pub(super) imported: Option<Vec<ParamType>>,
    /// Parameter positions that can supply every explicit value return, when proven.
    pub(super) return_sources: Option<FxHashSet<usize>>,
}

impl MethodContract {
    /// Prefer a local method declaration over an imported interface row.
    pub(super) fn params(&self) -> Option<&[ParamType]> {
        self.local.as_deref().or(self.imported.as_deref())
    }
}

/// Module-wide declaration index built before checking bodies; survives `reset`.
#[derive(Default)]
pub(in super::super) struct ModuleIndex {
    /// Declared record fields keyed by struct `DefId`, in declaration order.
    pub(super) record_fields: FxHashMap<DefId, Vec<RecordField>>,
    /// Indexed function contracts keyed by callee `DefId`.
    pub(super) functions: FxHashMap<DefId, FunctionContract>,
    /// Indexed class/contract method contracts keyed by `(class, method name)`.
    pub(super) methods: FxHashMap<(DefId, Symbol), MethodContract>,
}

impl ModuleIndex {
    /// Record a declared function or method's contract.
    pub(super) fn insert_function(
        &mut self,
        def_id: DefId,
        params: Vec<ParamType>,
        return_params: Option<FxHashSet<usize>>,
        is_kernel: bool,
    ) {
        self.functions.insert(
            def_id,
            FunctionContract {
                params,
                return_params,
                is_kernel,
            },
        );
    }

    /// Record a locally declared struct method's contract.
    pub(in super::super) fn insert_local_method(
        &mut self,
        class: DefId,
        name: Symbol,
        params: Vec<ParamType>,
        return_sources: Option<FxHashSet<usize>>,
    ) {
        let entry = self.methods.entry((class, name)).or_default();
        entry.local = Some(params);
        if return_sources.is_some() {
            entry.return_sources = return_sources;
        }
    }

    /// Seed an imported interface method contract without overwriting an earlier imported entry.
    pub(in super::super) fn seed_imported_method(
        &mut self,
        class: DefId,
        name: Symbol,
        params: Vec<ParamType>,
    ) {
        let entry = self.methods.entry((class, name)).or_default();
        entry.imported.get_or_insert(params);
    }

    /// Whether `def_id` is indexed as a kernel or kernel fragment.
    pub(super) fn is_kernel_fn(&self, def_id: DefId) -> bool {
        self.functions
            .get(&def_id)
            .is_some_and(|contract| contract.is_kernel)
    }

    /// Parameter contract for a local function `DefId`, if indexed.
    pub(super) fn function_params(&self, def_id: DefId) -> Option<&[ParamType]> {
        self.functions
            .get(&def_id)
            .map(|contract| contract.params.as_slice())
    }

    /// Return-parameter provenance for a local function `DefId`, if proven.
    pub(super) fn function_return_params(&self, def_id: DefId) -> Option<&FxHashSet<usize>> {
        self.functions
            .get(&def_id)
            .and_then(|contract| contract.return_params.as_ref())
    }

    /// Parameter contract for a class/contract method, preferring local over imported.
    pub(in super::super) fn method_params(
        &self,
        class: DefId,
        name: Symbol,
    ) -> Option<&[ParamType]> {
        self.methods
            .get(&(class, name))
            .and_then(MethodContract::params)
    }

    /// Return-parameter provenance for a local class method, if proven.
    pub(in super::super) fn method_return_params(
        &self,
        class: DefId,
        name: Symbol,
    ) -> Option<&FxHashSet<usize>> {
        self.methods
            .get(&(class, name))
            .and_then(|contract| contract.return_sources.as_ref())
    }
}
