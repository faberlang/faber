//! Reject known shape/order-changing methods on named collections being iterated.
//!
//! Single-source and lockstep iteration checking register source `DefId`s while
//! `control.rs` checks the body. Intrinsic call checking supplies a normalized
//! receiver place and its resolved registry entry; matching uses definition
//! identity and canonical intrinsic names, not the source locale's spelling.
//!
//! The rule is intentionally local: it does not follow aliases, object fields,
//! or mutation through arguments, and bracket stores do not pass through it.
//! The table covers lists, sets, maps, queues, and stacks. Ledgers share the map
//! intrinsic rows through receiver normalization in `intrinsics.rs`.
//! Nested loops retain outer registrations; normal return restores their depth.
//! Refusals append operand-type diagnostics and do not rewrite calls or stop
//! body checking. Absence of a diagnostic proves only that this shallow rule
//! found no forbidden call, not that the collection cannot change by another
//! route. There is no I/O; general mutation legality lives in `access.rs` and
//! intrinsic admission in `intrinsics.rs`. Body typing and flow changes follow
//! `control.rs`'s loop policy; only the iteration-root registrations are scoped
//! by this module.

use super::TypeChecker;
use crate::SemanticErrorKind;
use radix_hir::{DefId, HirBlock, HirExpression, HirExpressionKind};
use radix_intrinsics::{IntrinsicId, IntrinsicReceiver, MethodIntrinsic};
use radix_lexer::Span;

/// Issue attached when an intrinsic can invalidate an enclosing iteration's shape or order.
pub(super) const ISSUE_LOOP_COLLECTION_SHAPE_CHANGE: &str = "loop_collection_shape_change";

/// Canonical intrinsic receiver/name pairs forbidden on active iteration roots.
///
/// This is a conservative method-level rule: map insertion is included even if a
/// particular call only replaces a value. Matching the receiver kind as well as
/// the name avoids rejecting unrelated methods with the same spelling.
const SHAPE_CHANGING_METHODS: &[(IntrinsicReceiver, IntrinsicId)] = &[
    // list: append (appende and its sink twin immerge), extend, remove first/last,
    // in-place reverse, in-place sort.
    (IntrinsicReceiver::List, IntrinsicId::Append),
    (IntrinsicReceiver::List, IntrinsicId::Sink),
    (IntrinsicReceiver::List, IntrinsicId::Extend),
    (IntrinsicReceiver::List, IntrinsicId::RemoveFirst),
    (IntrinsicReceiver::List, IntrinsicId::RemoveLast),
    (IntrinsicReceiver::List, IntrinsicId::Reverse),
    (IntrinsicReceiver::List, IntrinsicId::Sort),
    // copia: add (adde and its sink twin immerge), remove.
    (IntrinsicReceiver::Set, IntrinsicId::Add),
    (IntrinsicReceiver::Set, IntrinsicId::Sink),
    (IntrinsicReceiver::Set, IntrinsicId::Delete),
    // tabula: put (even when it would only update), delete.
    (IntrinsicReceiver::Map, IntrinsicId::Put),
    (IntrinsicReceiver::Map, IntrinsicId::Delete),
    // queue: append, remove first.
    (IntrinsicReceiver::Queue, IntrinsicId::Append),
    (IntrinsicReceiver::Queue, IntrinsicId::RemoveFirst),
    // stack: append, remove last.
    (IntrinsicReceiver::Stack, IntrinsicId::Append),
    (IntrinsicReceiver::Stack, IntrinsicId::RemoveLast),
];

/// Test an already resolved intrinsic against the explicit shape/order table.
fn changes_shape(entry: &MethodIntrinsic) -> bool {
    SHAPE_CHANGING_METHODS.iter().any(|(receiver, name)| {
        *receiver == entry.receiver
            && Some(*name) == IntrinsicId::from_canonical_key(entry.faber_name)
    })
}

/// Extract a bare resolved path, also accepting the value non-null assertion wrapper.
///
/// `None` means the source is outside this rule's visible-root subset; no alias
/// or projection analysis is attempted. Only one value-assertion layer is
/// removed; the path is not reclassified by kind or type here.
fn iterated_def(source: &HirExpression) -> Option<DefId> {
    match &TypeChecker::method_receiver_place(source).kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        _ => None,
    }
}

impl TypeChecker<'_> {
    /// Check a loop body with visible source paths registered as iteration roots.
    ///
    /// Sources must already be checked HIR; they are inspected, not evaluated or
    /// typechecked here. Non-path sources are ignored. The saved vector depth
    /// preserves outer-loop roots, including duplicates, and is restored after
    /// `check_loop_block` returns. That helper owns flow invalidation and typing.
    /// An empty iterator still checks the body under any enclosing loop roots;
    /// this helper does not admit or reject the source carriers themselves.
    pub(super) fn check_loop_block_over<'s>(
        &mut self,
        sources: impl IntoIterator<Item = &'s HirExpression>,
        block: &mut HirBlock,
    ) {
        self.check_loop_block_guarded_over(sources, 0, None, None, block);
    }

    /// Check a loop body with optional first-class `until` and `if` guards while
    /// visible source paths are registered as iteration roots.
    pub(super) fn check_loop_block_guarded_over<'s>(
        &mut self,
        sources: impl IntoIterator<Item = &'s HirExpression>,
        guard_prelude_len: usize,
        until: Option<&mut HirExpression>,
        filter: Option<&mut HirExpression>,
        block: &mut HirBlock,
    ) {
        // Keep the outer prefix so an inner loop cannot hide mutation of an
        // outer source. Restoring by depth also preserves repeated source IDs.
        let depth = self.loop_iterated.len();
        self.loop_iterated
            .extend(sources.into_iter().filter_map(iterated_def));
        self.check_loop_block_guarded(guard_prelude_len, until, filter, block);
        self.loop_iterated.truncate(depth);
    }

    /// Diagnose a forbidden intrinsic on a registered iteration root.
    ///
    /// `place` must already be normalized with `method_receiver_place`; `entry`
    /// supplies canonical receiver/name identity, while `method` is only the
    /// display spelling for the diagnostic. Non-path receivers and unlisted
    /// methods are ignored. A match appends one error at `span` and leaves HIR
    /// unchanged; missing name/interner metadata uses the label `value`.
    /// Duplicate registrations do not duplicate diagnostics: membership is a
    /// single containment test. The resolved entry, not `method`, decides refusal.
    pub(super) fn check_loop_shape_method(
        &mut self,
        place: &HirExpression,
        entry: &MethodIntrinsic,
        method: &str,
        span: Span,
    ) {
        let HirExpressionKind::Path(def_id) = &place.kind else {
            return;
        };
        if !self.loop_iterated.contains(def_id) || !changes_shape(entry) {
            return;
        }
        let binding = self
            .binding_names
            .get(def_id)
            .or_else(|| self.resolver.get_symbol(*def_id).map(|symbol| &symbol.name))
            .and_then(|symbol| self.interner.map(|interner| interner.resolve(*symbol)))
            .unwrap_or("value")
            .to_owned();
        self.error_issue_with_args(
            SemanticErrorKind::OperandTypesInvalid,
            ISSUE_LOOP_COLLECTION_SHAPE_CHANGE,
            span,
            &[("binding", binding), ("method", method.to_owned())],
        );
    }
}
