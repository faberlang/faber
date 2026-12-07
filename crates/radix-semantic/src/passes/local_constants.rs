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
//! evaluator can also leave deferred or opaque values. Direct numeric parameter
//! members and their copies remain symbolic until specialization; operations
//! requiring witness-specific checks are not accepted here. No files are read and
//! no build-time code or external process is executed here.

use super::statics;
use crate::{Resolver, SemanticError, TypeTable};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_local, walk_program};
use radix_hir::{
    DefId, HirConst, HirId, HirItem, HirItemKind, HirLocal, HirModule, HirPresentation, HirStatic,
};
use radix_lexer::Interner;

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
/// nonconstant expressions, cycles, overflow, and division by zero. Empty results
/// mean no reportable fault, not necessarily full materialization of deferred
/// values. Successful scratch rewriting may extend `interner`, even though the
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
) -> Vec<SemanticError> {
    let marked: FxHashSet<DefId> = presentation
        .decls
        .ids_with_mark(radix_hir::HirDefMarkKind::CompileTimeLocal)
        .collect();
    if marked.is_empty() {
        return Vec::new();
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
        found: Vec::new(),
    };
    walk_program(&mut collector, hir);
    if collector.found.is_empty() {
        return Vec::new();
    }
    // New item IDs must not collide with any original expression ID, while
    // definition IDs stay unchanged so local-to-local references still resolve.
    let mut next_id = statics::max_hir_id(hir) + 1;
    for local in collector.found {
        let (Some(init), Some(ty)) = (local.init, local.ty) else {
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
                value: init,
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
    statics::fold_local_constants(&mut scratch, types, interner, resolver, &params.0)
}

/// Collect owned copies of marked locals across functions, methods, and entry.
///
/// Marks are declaration identities from the presentation sidecar; collecting
/// all of them before evaluation allows dependencies independent of walk order.
struct Collector<'a> {
    marked: &'a FxHashSet<DefId>,
    found: Vec<HirLocal>,
}

impl HirVisitor for Collector<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if self.marked.contains(&local.def_id) {
            self.found.push(local.clone());
        }
        // A marked initializer can itself contain blocks with marked locals.
        walk_local(self, local);
    }
}

#[derive(Default)]
struct WidthParams(FxHashSet<DefId>);

impl HirVisitor for WidthParams {
    fn visit_type_param(&mut self, param: &radix_hir::HirTypeParam) {
        use radix_hir::HirTypeParamConstraint;
        if matches!(
            param.constraint,
            HirTypeParamConstraint::Signed
                | HirTypeParamConstraint::Unsigned
                | HirTypeParamConstraint::Float
        ) {
            self.0.insert(param.def_id);
        }
    }
}
