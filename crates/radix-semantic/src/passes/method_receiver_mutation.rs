//! Infer receiver writes for locally declared class methods in typed HIR.
//!
//! `collect` reads one module, its type arena, and its interner, returning a
//! transient set keyed by class `DefId` and method `Symbol`. The scan recognizes
//! assignments, conversion assignments, increment/decrement, mutating receiver
//! intrinsics, and calls to methods already in the set, on places rooted at
//! `ego`. Lowering represents `ego` by the enclosing class's definition ID,
//! not a separate receiver-local ID. Repeated scans propagate known writes
//! through sibling and cross-class receiver calls until no new pair is added.
//!
//! `definite_assignment` uses the set to reject known mutators on write-once
//! names; `lint` uses it to avoid advising immutability for mutated locals.
//! This is not a complete effect or alias analysis: imported method bodies,
//! writes through local aliases, and mutable free-function arguments are not
//! followed. Absence from the set is not proof of purity. `collect_with_seed`
//! accepts caller-supplied pairs, such as imported receiver-write summaries, so
//! a local body that calls one of them enters the same fixed point without this
//! module reading another module's HIR. No HIR or companion state is changed, no
//! diagnostics are emitted, and no I/O is performed.

use crate::{Type, TypeId, TypeTable};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule, HirStatement,
    HirStatementKind,
};
use radix_intrinsics::{is_mutating_receiver, lookup_method_for_type_id};
use radix_lexer::{Interner, Symbol};

/// Known receiver-writing methods, keyed by module-local class and method name.
///
/// IDs and symbols belong to the input analysis. Empty means no writes were
/// inferred, including when no local methods exist; an absent pair is unknown
/// or unrecognized, not a certified non-mutating method. Consumers query the
/// receiver class after type normalization through `class_def`.
pub type MutatingMethods = FxHashSet<(DefId, Symbol)>;

/// Compute the monotone receiver-write summary for methods declared in `hir`.
///
/// Supply typed HIR with its matching arenas and acyclic alias/application
/// chains. Only local `Struct` methods enter the result. The structural function
/// visitor includes parameter defaults and nested expressions, not just executed
/// statements. Each iteration only adds pairs, so the number of declarations
/// bounds growth; cycles without a direct recognized write do not seed themselves.
/// The result owns no HIR and is valid only for the same bodies and analysis
/// identities. Neither inputs nor global state change.
///
/// # Panics
///
/// Panics if a traversed type ID or resolved method symbol is out of bounds.
pub fn collect(hir: &HirModule, types: &TypeTable, interner: &Interner) -> MutatingMethods {
    collect_with_seed(hir, types, interner, &MutatingMethods::default())
}

/// Compute the receiver-write summary starting from caller-supplied known pairs.
///
/// `seed` carries evidence this module cannot derive from `hir`, such as imported
/// method summaries keyed by the same consumer-local definition and symbol space.
/// Seeds are assumed proven and are never removed; every pair `collect` would
/// report without a seed is still reported. Same panics as `collect`.
pub fn collect_with_seed(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    seed: &MutatingMethods,
) -> MutatingMethods {
    let mut known = seed.clone();
    // Source order may put a caller before its mutating callee. Rescan until
    // every locally provable receiver-call edge has propagated its evidence.
    loop {
        let before = known.len();
        for item in &hir.items {
            let HirItemKind::Struct(strukt) = &item.kind else {
                continue;
            };
            for method in &strukt.methods {
                let key = (item.def_id, method.func.name);
                if known.contains(&key) {
                    continue;
                }
                let mut scan = SelfWriteScan {
                    self_def: item.def_id,
                    types,
                    interner,
                    known: &known,
                    found: false,
                };
                scan.visit_function(&method.func);
                if scan.found {
                    known.insert(key);
                }
            }
        }
        if known.len() == before {
            return known;
        }
    }
}

/// Prove a narrow, effect-free method body without relying on missing write evidence.
///
/// Only returns of paths, fields and literals (and empty/pass bodies) qualify.
/// Calls, aliases, stores and every unrecognized form remain unknown.
#[must_use]
pub fn proves_no_receiver_mutation(function: &HirFunction) -> bool {
    if function.body.is_none() {
        return false;
    }
    let mut scan = ReadOnlyScan { proven: true };
    scan.visit_function(function);
    scan.proven
}

struct ReadOnlyScan {
    proven: bool,
}

impl HirVisitor for ReadOnlyScan {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if matches!(
            stmt.kind,
            HirStatementKind::Return(_) | HirStatementKind::Pass
        ) {
            radix_hir::visit::walk_stmt(self, stmt);
        } else {
            self.proven = false;
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(
            expr.kind,
            HirExpressionKind::Path(_)
                | HirExpressionKind::Field(_, _)
                | HirExpressionKind::Literal(_)
                | HirExpressionKind::Empty
        ) {
            walk_expr(self, expr);
        } else {
            self.proven = false;
        }
    }
}

/// Return a receiver's class definition through references, aliases, and applications.
///
/// `ty` and every followed type must belong to `types`; wrapper chains must be
/// acyclic. Generic arguments are irrelevant to this name-level summary, so an
/// application follows only its base. `None` means the peeled type is not a
/// `Struct`, including optional or interface types. Invalid IDs panic.
pub(super) fn class_def(types: &TypeTable, ty: TypeId) -> Option<DefId> {
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) | Type::Alias(_, inner) => class_def(types, *inner),
        Type::Applied(base, _) => class_def(types, *base),
        _ => None,
    }
}

/// Find the path identity below field, index, dereference, and non-null projections.
///
/// `None` means the expression is outside these place shapes, including optional
/// chains and computed values. No alias lookup or type check is attempted;
/// returning a `DefId` alone does not prove writability or storage ownership.
pub(super) fn place_root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def) => Some(*def),
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::Deref(object) => place_root(object),
        HirExpressionKind::NonNull(inner, _) => place_root(inner),
        _ => None,
    }
}

/// One method's existential write query against the current fixed-point snapshot.
///
/// The first witness suffices; subsequent hooks stop descending, but the enclosing
/// fixed-point loop still considers other methods.
struct SelfWriteScan<'a> {
    /// Enclosing class identity, also used by lowered `ego` paths.
    self_def: DefId,
    types: &'a TypeTable,
    interner: &'a Interner,
    /// Methods proved mutating before this scan; never changed during the walk.
    known: &'a MutatingMethods,
    found: bool,
}

impl SelfWriteScan<'_> {
    /// Structural receiver roots count; local aliases of those roots do not.
    fn rooted_at_self(&self, place: &HirExpression) -> bool {
        place_root(place) == Some(self.self_def)
    }

    /// A call is evidence only with a typed receiver and either a known local
    /// method pair or a matching mutating intrinsic row. Unknowns do not reject.
    fn call_mutates(&self, receiver: &HirExpression, name: Symbol, arg_count: usize) -> bool {
        let Some(ty) = receiver.ty else {
            return false;
        };
        if class_def(self.types, ty).is_some_and(|def| self.known.contains(&(def, name))) {
            return true;
        }
        lookup_method_for_type_id(ty, self.types, self.interner.resolve(name), arg_count)
            .is_some_and(is_mutating_receiver)
    }
}

impl HirVisitor for SelfWriteScan<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.found {
            return;
        }
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind
            && self.rooted_at_self(&inc_dec.target)
        {
            self.found = true;
            return;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
                if self.rooted_at_self(target) =>
            {
                self.found = true;
                return;
            }
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if self.rooted_at_self(receiver)
                    && self.call_mutates(receiver, *name, args.len()) =>
            {
                self.found = true;
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Borrow the innermost expression after removing consecutive non-null assertions.
///
/// Other wrappers are retained. Returns `expr` itself when it is not `NonNull`;
/// no HIR is changed and no runtime assertion or type validation is performed.
/// Definite-assignment checking uses this to recognize a direct path receiver.
pub(super) fn unwrap_non_null(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::NonNull(inner, _) => unwrap_non_null(inner),
        _ => expr,
    }
}
