//! Validate local compile-time initializers with the module-constant evaluator.
//!
//! After successful typechecking and module-constant folding, `check` reads HIR
//! and the matching `HirPresentation::compile_time_locals` definition IDs. It
//! clones marked locals into a scratch module alongside already-folded module
//! constants, preserving `DefId`s so dependencies use the existing identity
//! graph. Imported constant values come from the supplied resolver interfaces.
//! The accepted expression subset and diagnostics belong to `statica`, not a
//! second evaluator here.
//!
//! Scratch folds are discarded: original local initializers, IDs, and
//! presentation witnesses remain unchanged. Only diagnostics and any newly
//! interned fold-result text leave the pass. This is admission, not runtime
//! initialization or a proof that every initializer becomes a literal; the
//! evaluator can also leave deferred or opaque values. Scalar width-dependent
//! locals in specializable templates carry obligations to the concrete instance.

use super::statics;
use crate::{Resolver, SemanticError, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_program};
use radix_hir::{
    DefId, HirConst, HirId, HirItem, HirItemKind, HirLocal, HirModule, HirPresentation, HirStatic,
};
use radix_lexer::{Interner, Symbol};
use radix_syntax::NumericParamKind;

/// Admission fact for one marked local.
///
/// `owner` is the enclosing function's definition and `local` the binding;
/// `dependencies` lists the marked locals of the same owner its initializer
/// reads directly. `deferred` marks an initializer that waits for a concrete
/// width witness: specialization of `owner` must re-evaluate the closure of
/// such roots through `dependencies` with the instance's witness before the
/// instance is published.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalConstantFact {
    pub owner: DefId,
    pub local: DefId,
    pub dependencies: Vec<DefId>,
    pub deferred: bool,
}

/// Admission result: reportable diagnostics plus one fact per marked local.
#[derive(Debug, Default)]
pub struct LocalConstantAdmission {
    pub errors: Vec<SemanticError>,
    pub facts: Vec<LocalConstantFact>,
}

/// Check marked local constants without rewriting the caller's HIR.
///
/// HIR, presentation, types, interner, and resolver must come from one analysis.
/// Call only after successful typing and `statics::fold_with_imports`: module
/// constants copied into scratch must already be valid so new diagnostics can
/// be attributed to locals. Presentation marks declarations by `DefId`, not by
/// initializer shape; an empty mark list or no matching locals returns no errors.
/// A marked local missing an initializer or type is skipped, not repaired here.
///
/// Returns the scratch evaluator's structured diagnostics unchanged, including
/// nonconstant expressions, cycles, overflow, and division by zero, and the
/// locals whose initializer needs a width witness. Empty results mean no
/// reportable fault, not necessarily full materialization of deferred values.
/// Successful scratch rewriting may extend `interner`, even though the
/// rewritten scratch HIR is discarded. The resolver is queried, not loaded.
///
/// # Panics
///
/// Temporary item/node IDs use unchecked `u32` increments and may panic on
/// exhaustion in overflow-checked builds. Leave ID headroom for scratch items
/// and folding. Invalid type IDs or symbols can also panic in the evaluator.
pub fn check(
    hir: &HirModule,
    presentation: &HirPresentation,
    types: &TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> LocalConstantAdmission {
    let marked: FxHashSet<DefId> = presentation
        .decls
        .ids_with_mark(radix_hir::HirDefMarkKind::CompileTimeLocal)
        .collect();
    if marked.is_empty() {
        return LocalConstantAdmission::default();
    }
    // Only marked module constants belong to the evaluator's dependency
    // environment; ordinary runtime stores must not become constant leaves.
    let mut scratch = HirModule {
        items: hir
            .items
            .iter()
            .filter(|item| {
                matches!(&item.kind, HirItemKind::Constant(konst) if konst.statica.is_some())
            })
            .cloned()
            .collect(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut collector = Collector {
        marked: &marked,
        owner: None,
        found: Vec::new(),
    };
    walk_program(&mut collector, hir);
    if collector.found.is_empty() {
        return LocalConstantAdmission::default();
    }
    // New item IDs must not collide with any original expression ID, while
    // definition IDs stay unchanged so local-to-local references still resolve.
    let mut next_id = statics::max_hir_id(hir) + 1;
    for owned in &collector.found {
        let local = &owned.local;
        let (Some(init), Some(ty)) = (&local.init, local.ty) else {
            continue;
        };
        scratch.items.push(HirItem {
            id: HirId(next_id),
            def_id: local.def_id,
            annotations: Vec::new(),
            span: init.span,
            kind: HirItemKind::Constant(HirConst {
                name: local.name,
                ty: Some(ty),
                value: init.clone(),
                mutable: false,
                is_await: false,
                statica: Some(HirStatic {
                    authored: None,
                    size_decl: false,
                }),
            }),
        });
        next_id += 1;
    }

    let mut params = WidthParams::default();
    walk_program(&mut params, hir);
    for item in &hir.items {
        if let HirItemKind::Function(function) = &item.kind {
            let families: FxHashMap<_, _> = function
                .type_params
                .iter()
                .filter_map(|param| {
                    params
                        .members
                        .get(&param.def_id)
                        .map(|family| (param.name, *family))
                })
                .collect();
            if !families.is_empty() {
                params.families.insert(item.def_id, families);
            }
        }
    }
    for owned in &collector.found {
        if let Some(owner) = owned.owner
            && params.families.contains_key(&owner)
        {
            params.owners.insert(owned.local.def_id, owner);
        }
    }
    let (errors, deferred) = statics::fold_local_constants(
        &mut scratch,
        types,
        interner,
        resolver,
        Some(&params),
        None,
        None,
    );
    if !errors.is_empty() {
        return LocalConstantAdmission {
            errors,
            facts: Vec::new(),
        };
    }
    let deferred: FxHashSet<_> = deferred.into_iter().collect();
    if deferred.is_empty() {
        return LocalConstantAdmission::default();
    }
    let mut facts: Vec<_> = collector
        .found
        .iter()
        .filter_map(|owned| {
            let owner = params.owner(owned.local.def_id)?;
            let init = owned.local.init.as_ref()?;
            Some(LocalConstantFact {
                owner,
                local: owned.local.def_id,
                dependencies: direct_marked_reads(init, &marked),
                deferred: deferred.contains(&owned.local.def_id),
            })
        })
        .collect();
    let mut needed = deferred.clone();
    let mut pending: Vec<_> = deferred.into_iter().collect();
    let by_local: FxHashMap<_, _> = facts.iter().map(|fact| (fact.local, fact)).collect();
    while let Some(local) = pending.pop() {
        if let Some(fact) = by_local.get(&local) {
            pending.extend(
                fact.dependencies
                    .iter()
                    .copied()
                    .filter(|dep| needed.insert(*dep)),
            );
        }
    }
    facts.retain(|fact| needed.contains(&fact.local));
    LocalConstantAdmission { errors, facts }
}

/// Marked locals an initializer reads directly by path.
fn direct_marked_reads(init: &radix_hir::HirExpression, marked: &FxHashSet<DefId>) -> Vec<DefId> {
    struct Reads<'a> {
        marked: &'a FxHashSet<DefId>,
        found: Vec<DefId>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Path(def_id) = &expr.kind
                && self.marked.contains(def_id)
                && !self.found.contains(def_id)
            {
                self.found.push(*def_id);
            }
            walk_expr(self, expr);
        }
    }
    let mut reads = Reads {
        marked,
        found: Vec::new(),
    };
    reads.visit_expr(init);
    reads.found
}

/// Collect owned copies of marked locals across functions, methods, and entry.
///
/// Marks are declaration identities from the presentation sidecar; collecting
/// all of them before evaluation allows dependencies independent of walk order.
struct Collector<'a> {
    marked: &'a FxHashSet<DefId>,
    /// Enclosing function definition of the locals being collected.
    owner: Option<DefId>,
    found: Vec<OwnedLocal>,
}

/// A marked local with the function that owns it.
struct OwnedLocal {
    owner: Option<DefId>,
    local: HirLocal,
}

impl Collector<'_> {
    fn walk_function(&mut self, owner: DefId, function: &radix_hir::HirFunction) {
        let previous = self.owner.replace(owner);
        self.visit_function(function);
        self.owner = previous;
    }
}

impl HirVisitor for Collector<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if let HirItemKind::Function(function) = &item.kind {
            for annotation in &item.annotations {
                self.visit_annotation(annotation);
            }
            self.walk_function(item.def_id, function);
            return;
        }
        radix_hir::visit::walk_item(self, item);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if self.marked.contains(&local.def_id) {
            self.found.push(OwnedLocal {
                owner: self.owner,
                local: local.clone(),
            });
        }
        // A marked initializer can itself contain blocks with marked locals.
        walk_local(self, local);
    }
}

#[derive(Default)]
pub(super) struct WidthParams {
    members: FxHashMap<DefId, NumericParamKind>,
    owners: FxHashMap<DefId, DefId>,
    families: FxHashMap<DefId, FxHashMap<Symbol, NumericParamKind>>,
}

impl WidthParams {
    pub(super) fn owner(&self, local: DefId) -> Option<DefId> {
        self.owners.get(&local).copied()
    }

    pub(super) fn member_family(&self, receiver: DefId) -> Option<NumericParamKind> {
        self.members.get(&receiver).copied()
    }

    pub(super) fn family(&self, owner: DefId, name: Symbol) -> Option<NumericParamKind> {
        self.families.get(&owner)?.get(&name).copied()
    }
}

impl HirVisitor for WidthParams {
    fn visit_type_param(&mut self, param: &radix_hir::HirTypeParam) {
        if let Some(
            family @ (NumericParamKind::Signed
            | NumericParamKind::Unsigned
            | NumericParamKind::Float),
        ) = param.constraint.numeric_family()
        {
            self.members.insert(param.def_id, family);
        }
    }
}
