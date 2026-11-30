//! Direct live `tuus<T>.cursor()` provenance queries over typed HIR.
//!
//! Recognizes a canonical method spelling and receiver definition identity, then
//! maps directly initialized local `DefId`s to their payload `TypeId`s. HIR, type
//! IDs, the supplied `tuus` definition, and symbol resolution must all describe
//! the same analysis run. No alias peeling or transitive dataflow is performed;
//! a payload is not the cursor wrapper type or a borrow/liveness proof.
//!
//! These queries only read HIR and type data, allocate the returned local map,
//! and invoke the caller's symbol callback; they do not emit diagnostics, touch
//! files, or create runtime cursors. The neighbouring
//! `passes::live_tuus_cursor_escape` pass consumes direct-call and local
//! provenance to enforce allowed uses; recognition alone does not prove that a
//! cursor value is legal or cannot escape. Missing facts are nonmatches, not
//! errors, so consumers requiring complete coverage must run after typing.

use crate::{Type, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirLocal, HirModule};
use radix_lexer::Symbol;

/// Return the payload type of a direct, canonical `tuus<T>.cursor()` call.
///
/// Matches only a `MethodCall` named `cursor` with no explicit type arguments
/// or value arguments. The receiver must already have exactly the type shape
/// `Applied(Struct(tuus_def_id), [Type(T)])`; aliases and access wrappers are not
/// normalized. Neither the call's own result type nor method resolution metadata
/// is inspected, so typechecking must establish call validity separately. The
/// returned `T` is the receiver's type argument, not the cursor's result type or
/// evidence that its payload satisfies any trait or access requirement.
///
/// Supply the registered `tuus` definition ID, the HIR's matching `TypeTable`,
/// and a resolver for its interned method symbols. `None` for `tuus_def_id`
/// disables recognition. Returns `None` also for missing receiver type, a
/// different receiver identity or generic arity/kind, or any other expression.
/// A successful payload ID is table-local identity in `types`, not a new type.
/// Its entry is returned without dereferencing or validating that payload ID.
/// The callback resolves canonical HIR spelling, not an authored locale alias;
/// it can be invoked even when `tuus_def_id` is `None`, since receiver identity
/// is tested after spelling and receiver shape.
///
/// # Panics
///
/// Panics if a traversed receiver/base type ID is outside `types`. The supplied
/// symbol callback must accept the method symbol; its panics propagate.
pub fn tuus_cursor_method_payload<'a>(
    expr: &HirExpression,
    tuus_def_id: Option<DefId>,
    resolve_symbol: impl Fn(Symbol) -> &'a str,
    types: &TypeTable,
) -> Option<TypeId> {
    let HirExpressionKind::MethodCall(receiver, method, type_args, args, _) = &expr.kind else {
        return None;
    };
    if !type_args.is_empty() || !args.is_empty() {
        return None;
    }
    if resolve_symbol(*method) != "cursor" {
        return None;
    }
    let receiver_ty = receiver.ty?;
    let Type::Applied(base, type_args) = types.get(receiver_ty) else {
        return None;
    };
    if type_args.len() != 1 {
        return None;
    }
    let Type::Struct(def_id) = types.get(*base) else {
        return None;
    };
    // Spelling alone would classify unrelated user-defined cursor methods.
    // Receiver definition identity keeps recognition tied to the builtin family.
    if tuus_def_id != Some(*def_id) {
        return None;
    }
    match type_args[0] {
        radix_types::AppliedArg::Type(id) => Some(id),
        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
    }
}

/// Collect directly initialized cursor locals as `local DefId -> payload TypeId`.
///
/// Walks items and entry through the HIR visitor, including nested local
/// initializers. Only the initializer expression itself is recognized by
/// [`tuus_cursor_method_payload`]; assignment, copying from another local, and
/// enclosing expression wrappers do not propagate provenance. This is a
/// module-wide identity map, not a point-in-time liveness analysis: bindings in
/// all visited branches and nested bodies are collected regardless of execution
/// or reachability, and no entry is removed at a lexical scope boundary.
///
/// IDs must be unique/coherent within `hir` and belong to the accompanying
/// analysis state. Supply the same receiver definition and symbol resolver as
/// for the recognizer. An empty map means no direct initializers matched;
/// `tuus_def_id == None` always produces an empty map, but still walks the HIR
/// and can invoke the symbol callback. The returned owned map borrows no HIR,
/// but its IDs are meaningful only with that module and table. Collection does
/// not check confinement; pass the same HIR and arenas to escape checking.
///
/// # Panics
///
/// Panics under the same invalid-ID or callback conditions as
/// [`tuus_cursor_method_payload`].
pub fn collect_live_tuus_cursor_locals<'a>(
    hir: &HirModule,
    tuus_def_id: Option<DefId>,
    resolve_symbol: &impl Fn(Symbol) -> &'a str,
    types: &TypeTable,
) -> FxHashMap<DefId, TypeId> {
    /// Visitor state is local to this collection; no global definition cache
    /// can safely key these module-local IDs across separate analyses.
    struct Collector<'b, 'a> {
        /// Registered builtin identity, or `None` to recognize no calls.
        tuus_def_id: Option<DefId>,
        /// Resolves method symbols using the input module's interner.
        resolve_symbol: &'b (dyn Fn(Symbol) -> &'a str + 'b),
        /// Companion arena for receiver and payload identities.
        types: &'b TypeTable,
        /// Direct local bindings found so far, independent of lexical scope.
        locals: FxHashMap<DefId, TypeId>,
    }

    impl radix_hir::visit::HirVisitor for Collector<'_, '_> {
        /// Recognize this binding without pruning its initializer subtree.
        fn visit_local(&mut self, local: &HirLocal) {
            if let Some(init) = &local.init
                && let Some(payload) = tuus_cursor_method_payload(
                    init,
                    self.tuus_def_id,
                    self.resolve_symbol,
                    self.types,
                )
            {
                self.locals.insert(local.def_id, payload);
            }
            // An initializer may contain nested blocks or closures with their
            // own locals; a match at this binding must not hide those bindings.
            radix_hir::visit::walk_local(self, local);
        }
    }

    let mut collector = Collector {
        tuus_def_id,
        resolve_symbol,
        types,
        locals: FxHashMap::default(),
    };
    radix_hir::visit::HirVisitor::visit_program(&mut collector, hir);
    collector.locals
}

/// Whether an expression is a direct cursor call or a path in `live_locals`.
///
/// The map should come from [`collect_live_tuus_cursor_locals`] for the same
/// module and type table. Path membership alone suffices: the stored payload
/// is not checked against `expr.ty`, and this query does not follow aliases,
/// wrappers, projections, or assignments. `false` means no direct provenance
/// was recognized, not proof that arbitrary data cannot contain a cursor.
///
/// A missing `tuus_def_id` disables only direct-call recognition; paths already
/// present in the supplied map still match. Empty maps likewise do not disable
/// direct-call recognition. No HIR or analysis tables are changed. Callers must
/// check the enclosing use separately: this query has no return/call/iteration
/// context and cannot determine whether a recognized value is permitted there.
///
/// # Panics
///
/// Panics under the same invalid-ID or callback conditions as
/// [`tuus_cursor_method_payload`].
pub fn expr_is_live_tuus_cursor_value<'a>(
    expr: &HirExpression,
    live_locals: &FxHashMap<DefId, TypeId>,
    tuus_def_id: Option<DefId>,
    resolve_symbol: impl Fn(Symbol) -> &'a str,
    types: &TypeTable,
) -> bool {
    if tuus_cursor_method_payload(expr, tuus_def_id, &resolve_symbol, types).is_some() {
        return true;
    }
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    live_locals.contains_key(def_id)
}
