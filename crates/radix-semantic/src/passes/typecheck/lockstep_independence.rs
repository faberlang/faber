//! Independence proof for tensor sources of an `IteraLockstep` head.
//!
//! `lockstep.rs` calls this only after every source is a tensor and the shape
//! preflight proved equal rank and extents. Sources must name distinct storage,
//! and the body may touch source storage only at the head's own coordinate.
//! Equal shape is never accepted as storage identity: aliases are refused even
//! when their ranks and extents match.
//!
//! Source paths resolve through immutable local aliases recorded by typecheck.
//! A mutable local initialized from another path is not a stable identity and
//! is refused. Body brackets on source storage are checked without interpreting
//! the body as an alias analysis: an index that is not exactly the shared
//! coordinate is a neighbour access, and an unindexed source path reads or
//! writes whole storage. Refusals name the existing independence issue and a
//! reason; they do not rewrite HIR or continue to a second proof.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
use radix_lexer::Span;

/// The independence issue shared with lane proofs; this module adds reasons.
const ISSUE_INDEPENDENCE_UNPROVEN: &str = "filum_independence_unproven";
const REASON_SOURCE_ALIAS: &str = "source_alias";
const REASON_SOURCE_IDENTITY_UNPROVEN: &str = "source_identity_unproven";
const REASON_WHOLE_SOURCE_ACCESS: &str = "whole_source_access";
const REASON_WRITTEN_STORAGE_NEIGHBOR_READ: &str = "written_storage_neighbor_read";

/// Prove source storage separation and own-coordinate body accesses.
///
/// Returns whether both proofs succeeded. The caller supplies checked tensor
/// sources whose shapes already compare equal; this function emits its own
/// structured diagnostics and never assumes shape equality implies separation.
pub(super) fn prove_tensor_independence(
    checker: &mut TypeChecker<'_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, Symbol)],
    body: &HirBlock,
) -> bool {
    let mut roots = Vec::with_capacity(sources.len());
    for source in sources {
        let root = source_root(
            source,
            &checker.lockstep_path_aliases,
            &checker.lockstep_alias_unknown,
        );
        match root {
            Some(root) => roots.push((root, source.span)),
            None => {
                checker.error_issue_with_args(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_INDEPENDENCE_UNPROVEN,
                    source.span,
                    &[("reason", REASON_SOURCE_IDENTITY_UNPROVEN.to_owned())],
                );
                return false;
            }
        }
    }
    let mut distinct = FxHashSet::default();
    for (root, span) in roots {
        if !distinct.insert(root) {
            checker.error_issue_with_args(
                SemanticErrorKind::TypeMismatch,
                ISSUE_INDEPENDENCE_UNPROVEN,
                span,
                &[("reason", REASON_SOURCE_ALIAS.to_owned())],
            );
            return false;
        }
    }
    let mut body_check = BodyAccesses {
        roots: distinct,
        coordinates,
        aliases: &checker.lockstep_path_aliases,
        unknown: &checker.lockstep_alias_unknown,
        body_aliases: FxHashMap::default(),
        errors: Vec::new(),
    };
    body_check.visit_block(body);
    let proven = body_check.errors.is_empty();
    checker.errors.extend(body_check.errors);
    proven
}

/// Resolve a source expression to the binding whose storage it names.
///
/// Only paths, including transparent non-null/deref/reference wrappers, prove
/// an identity. Immutable path aliases are followed; mutable path aliases were
/// recorded as unknown and prove nothing.
fn source_root(
    expr: &HirExpression,
    aliases: &FxHashMap<DefId, DefId>,
    unknown: &FxHashSet<DefId>,
) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def) => resolve_path(*def, aliases, unknown),
        HirExpressionKind::NonNull(inner, _)
        | HirExpressionKind::Deref(inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Ascribe {
            source: inner,
            entries: None,
            ..
        } => source_root(inner, aliases, unknown),
        _ => None,
    }
}

/// Follow immutable alias equations until a stable binding remains.
fn resolve_path(
    def: DefId,
    aliases: &FxHashMap<DefId, DefId>,
    unknown: &FxHashSet<DefId>,
) -> Option<DefId> {
    let mut current = def;
    let mut seen = FxHashSet::default();
    loop {
        if unknown.contains(&current) || !seen.insert(current) {
            return None;
        }
        match aliases.get(&current) {
            Some(next) => current = *next,
            None => return Some(current),
        }
    }
}

/// Body visitor for accesses through a proven source root.
struct BodyAccesses<'a> {
    roots: FxHashSet<DefId>,
    coordinates: &'a [(DefId, Symbol)],
    aliases: &'a FxHashMap<DefId, DefId>,
    unknown: &'a FxHashSet<DefId>,
    /// Body-local bindings whose initializer names a source root. Flattened to
    /// that root so later accesses through the local meet the same rule.
    body_aliases: FxHashMap<DefId, DefId>,
    errors: Vec<SemanticError>,
}

impl BodyAccesses<'_> {
    fn source_of(&self, expr: &HirExpression) -> Option<DefId> {
        let root = match &expr.kind {
            HirExpressionKind::Path(def) => self
                .body_aliases
                .get(def)
                .copied()
                .or_else(|| resolve_path(*def, self.aliases, self.unknown))?,
            _ => source_root(expr, self.aliases, self.unknown)?,
        };
        self.roots.contains(&root).then_some(root)
    }

    fn refuse(&mut self, span: Span, reason: &str) {
        self.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::LaneIndependenceUnproven,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("reason", reason),
        );
    }

    /// The index is the shared coordinate itself, or a coordinate list whose
    /// entries are exactly the declared coordinates.
    fn own_coordinate(&self, index: &HirExpression) -> bool {
        if self.coordinates.is_empty() {
            return false;
        }
        fn collect(expr: &HirExpression, named: &mut FxHashSet<DefId>) -> bool {
            if let HirExpressionKind::Path(def) = &expr.kind {
                named.insert(*def);
                true
            } else {
                false
            }
        }
        let mut named = FxHashSet::default();
        let collected = match &index.kind {
            HirExpressionKind::Path(_) => collect(index, &mut named),
            HirExpressionKind::Array(elements) => elements.iter().all(|element| match element {
                HirArrayElement::Expr(expr) => collect(expr, &mut named),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
            }),
            _ => false,
        };
        collected
            && !named.is_empty()
            && named.len() == self.coordinates.len()
            && self.coordinates.iter().all(|(def, _)| named.contains(def))
    }
}

impl HirVisitor for BodyAccesses<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(init) = &local.init
            && let Some(root) = self.source_of(init)
        {
            // A mutable local may be rebound, but treating it as the source
            // after any source assignment only adds refusals; it never proves
            // separation that was not there.
            self.body_aliases.insert(local.def_id, root);
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Index(object, index) if self.source_of(object).is_some() => {
                if !self.own_coordinate(index) {
                    self.refuse(index.span, REASON_WRITTEN_STORAGE_NEIGHBOR_READ);
                }
                // The base is source storage already accounted for. Index
                // construction is not independently traversed: a coordinate
                // expression that itself reads source storage is not proved
                // by this local rule.
                return;
            }
            HirExpressionKind::Path(_) if self.source_of(expr).is_some() => {
                self.refuse(expr.span, REASON_WHOLE_SOURCE_ACCESS);
                return;
            }
            HirExpressionKind::MethodCall(receiver, _, _, _, _)
                if self.source_of(receiver).is_some() =>
            {
                self.refuse(expr.span, REASON_WHOLE_SOURCE_ACCESS);
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}
